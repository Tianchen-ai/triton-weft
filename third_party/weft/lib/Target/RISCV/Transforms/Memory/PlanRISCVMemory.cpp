#include "Weft/Target/RISCV/RISCVPasses.h"
#include "Transforms/Memory/PointerMemory.h"
#include "Weft/Dialect/RISCV/IR/Layout.h"
#include "Weft/Dialect/RISCV/IR/VectorTile.h"
#include "Weft/Dialect/RISCV/IR/Memory.h"

#include "Transforms/Support/RISCVPhysicalSupport.h"
#include "Analysis/LocalMemory.h"
#include "Transforms/Contraction/ContractionSupply.h"
#include "Transforms/Memory/FieldStores.h"
#include "Transforms/Memory/FieldReads.h"
#include "Transforms/Representation/NumericalValidity.h"

#include "Weft/Dialect/Kernel/IR/KernelDialect.h"
#include "Weft/Dialect/RISCV/IR/RISCVDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>

using namespace weft;

namespace {

mlir::FailureOr<mlir::Value> materializeLookupSnapshot(
    mlir::Value table, mlir::Operation *consumer, mlir::IRRewriter &b) {
  auto type = mlir::cast<riscv::ValueType>(table.getType());
  mlir::OpBuilder::InsertionGuard guard(b);
  auto definition = table.getDefiningOp();
  if (definition) b.setInsertionPointAfter(definition);
  else b.setInsertionPointToStart(table.getParentBlock());
  auto owner = definition ? definition : consumer;
  mlir::Value storage = table;
  if (type.getLayout().getCarrier() != "local") {
    int64_t identity = riscv_internal::lastLocalIdentity(consumer->getParentOfType<mlir::ModuleOp>());
    auto allocated = riscv_internal::allocateLocalValue(b, type, owner, identity);
    if (mlir::failed(allocated) || mlir::failed(riscv_internal::initializeLocalValue(b, *allocated, table, owner)))
      return mlir::failure();
    storage = *allocated;
  }
  auto view = riscv_internal::localView(b, storage, owner);
  if (mlir::failed(view)) return consumer->emitError("saved lookup value lost its numerical snapshot geometry"), mlir::failure();
  return *view;
}

// A logical flattened table index follows row-major coordinates, even when
// storage is transposed, broadcast or padded. Resolve that map in the physical
// program; the terminal gather only receives element offsets.
mlir::LogicalResult materializeLookupStorageOffsets(riscv::LookupOp op, mlir::IRRewriter &b) {
  auto table = mlir::dyn_cast<riscv::MemDescType>(op.getTable().getType());
  if (!table || riscv::hasContiguousDenseStorage(table) || op->hasAttr("weft.riscv.lookup_storage_offsets"))
    return mlir::success();
  auto loc = op.getLoc();
  b.setInsertionPoint(op);
  auto u64 = mlir::IntegerType::get(b.getContext(), 64, mlir::IntegerType::Unsigned);
  mlir::Type domain = u64;
  if (auto input = mlir::dyn_cast<riscv::ValueType>(op.getIndices().getType())) {
    auto type = riscv::ValueType::get(b.getContext(), u64, input.getShape(), input.getAxisIds(),
        riscv_internal::unassignedLayout(b, input.getAxisIds().asArrayRef()));
    auto layout = riscv_internal::projectLayout(b, type, input.getLayout(), op->getParentOfType<riscv::KernelOp>().getTarget());
    if (!layout) return op.emitError("lookup address width has no legal target carrier");
    domain = riscv_internal::withLayout(type, layout);
  }
  auto cast = [&](mlir::Value value, mlir::Type type) -> mlir::Value {
    if (value.getType() == type) return value;
    return riscv::CastOp::create(b, loc, type, value, riscv_internal::unselectedLeaf(b));
  };
  auto binary = [&](mlir::Value a, mlir::Value c, llvm::StringRef kind) -> mlir::Value {
    return riscv::BinaryOp::create(b, loc, domain, a, c, kind, riscv_internal::unselectedLeaf(b));
  };
  mlir::Value remaining = cast(op.getIndices(), domain);
  mlir::Value offset = riscv::ConstantOp::create(b, loc, u64, b.getIntegerAttr(u64, 0));
  for (int64_t axis = table.getShape().size(); axis-- > 0;) {
    mlir::Value coordinate = remaining;
    if (axis) {
      mlir::Value extent = b.createOrFold<riscv::ExtentOp>(loc, b.getIndexType(), op.getTable(), axis);
      extent = cast(extent, u64);
      coordinate = binary(remaining, extent, "mod");
      remaining = binary(remaining, extent, "div");
    }
    mlir::Value stride;
    if (auto view = op.getTable().getDefiningOp<riscv::MemoryViewOp>()) stride = view.getStrides()[axis];
    else if (auto view = op.getTable().getDefiningOp<riscv::LocalViewOp>()) stride = view.getStrides()[axis];
    else if (table.getStrides()[axis] >= 0)
      stride = mlir::arith::ConstantIndexOp::create(b, loc, table.getStrides()[axis]);
    else if (auto argument = riscv::denseArgumentStride(op.getTable(), table.getAxisIds()[axis]))
      stride = riscv::StrideOp::create(b, loc, b.getIndexType(), argument->first, argument->second);
    if (!stride) return op.emitError("lookup storage map lost an explicit descriptor stride");
    offset = binary(offset, binary(coordinate, cast(stride, u64), "mul"), "add");
  }
  op.getIndicesMutable().assign(offset);
  op->setAttr("weft.riscv.lookup_storage_offsets", b.getUnitAttr());
  return mlir::success();
}

mlir::LogicalResult materializeLookupAddressWidth(riscv::LookupOp op,
                                                mlir::IRRewriter &b) {
  auto indices = mlir::dyn_cast<riscv::ValueType>(op.getIndices().getType());
  auto table = mlir::dyn_cast<riscv::MemDescType>(op.getTable().getType());
  if (!indices || !table || indices.getLayout().getCarrier() != "rvv")
    return mlir::success();
  auto integer = mlir::dyn_cast<mlir::IntegerType>(indices.getElementType());
  if (!integer || !integer.isUnsigned() || !table.getStorageBits() ||
      table.getStorageBits() % 8)
    return op.emitError("indexed lookup requires unsigned byte-addressable offsets");
  uint64_t bytes = table.getStorageBits() / 8;
  if (bytes == 1) return mlir::success();
  auto range = riscv_internal::integerRange(op.getIndices());
  if (!range) range = analysis::integerTypeRange(integer);
  if (!range || range->minimum < 0 || range->maximum.getActiveBits() > 64)
    return op.emitError("indexed lookup has no bounded unsigned address domain");
  // RVV scales element indices in their selected carrier before gathering.
  // Prove that the byte offset fits, rather than wrapping a narrow source index.
  llvm::APInt maximum = range->maximum.zextOrTrunc(128) * llvm::APInt(128, bytes);
  unsigned width = std::max(8u, integer.getWidth());
  auto target = op->getParentOfType<riscv::KernelOp>().getTarget();
  while (width < maximum.getActiveBits() && width < 64) width *= 2;
  if (width < maximum.getActiveBits() ||
      !llvm::is_contained(target.getSupportedSEW().asArrayRef(), width))
    return op.emitError("indexed lookup byte offsets exceed the target address carriers");
  if (width == integer.getWidth()) return mlir::success();
  auto element = mlir::IntegerType::get(b.getContext(), width,
                                      mlir::IntegerType::Unsigned);
  auto type = riscv::ValueType::get(b.getContext(), element, indices.getShape(),
                                  indices.getAxisIds(), indices.getLayout());
  auto layout = riscv_internal::projectLayout(b, type, indices.getLayout(), target);
  if (!layout) return op.emitError("lookup address extension has no legal target layout");
  b.setInsertionPoint(op);
  auto extended = riscv::CastOp::create(b, op.getLoc(),
      riscv_internal::withLayout(type, layout), op.getIndices(),
      riscv_internal::unselectedLeaf(b));
  riscv_internal::copyOrigin(op, extended);
  op.getIndicesMutable().assign(extended.getResult());
  return mlir::success();
}

bool preferUnitStrideProbe(mlir::Value memory, mlir::Type value) {
  auto descriptor = mlir::dyn_cast<riscv::MemDescType>(memory.getType());
  auto numeric = mlir::dyn_cast<riscv::ValueType>(value);
  if (!descriptor || !numeric || !riscv::hasDynamicDenseStride(descriptor, value))
    return false;
  int64_t laneAxis = 0;
  for (auto [axis, lanes] : llvm::zip(numeric.getAxisIds().asArrayRef(),
                                     numeric.getLayout().getLaneFactors().asArrayRef()))
    if (lanes > 1) laneAxis = axis;
  return riscv::isInnermostDenseAxis(memory, laneAxis);
}

using RegularIndex = riscv_internal::RegularIndexRelation;

struct RegularGatherCandidate {
  riscv::ExtractOp extract;
  riscv::ConvertLayoutOp resultConversion;
  llvm::SmallVector<riscv::ConvertLayoutOp> inputConversions;
  riscv::FieldOp field;
  riscv::ValueType resultType;
  mlir::Value index;
  int64_t sourceAxis = 0;
  int64_t reductionAxis = 0;
  int64_t base = 0;
  int64_t stride = 1;
  int64_t repeat = 1;
  int64_t lanes = 0;
  mlir::Value dynamicBase;
  llvm::SmallVector<int64_t> partBases;
};

struct ReplicaAffineIndex {
  int64_t constant = 0;
  int64_t dynamicMultiple = 0;
  llvm::DenseMap<int64_t, int64_t> axisCoefficients;
};

std::optional<ReplicaAffineIndex>
analyzeReplicaAffineIndex(mlir::Value value, unsigned depth = 0);

struct ScalarReplicaGatherPlan {
  int64_t arity = 0;
  llvm::SmallVector<int64_t> candidates;
  llvm::SmallVector<int64_t> keys;
  llvm::SmallVector<int64_t> localBases;
};

struct VectorReplicaGatherPlan {
  int64_t laneCount = 0;
  llvm::SmallVector<int64_t> sourceParts;
  llvm::SmallVector<int64_t> indexParts;
};

struct UnitEntryWindowPlan {
  mlir::Value base;
  llvm::SmallVector<int64_t> entryAxes;
  llvm::SmallVector<int64_t> entryExtents;
};

struct AffineWindowPlan {
  mlir::Value base;
  llvm::SmallVector<int64_t> axes;
  llvm::SmallVector<int64_t> extents;
};

using IndexedEntryLoadPlan = riscv_internal::IndexedEntryRelation;

std::optional<int64_t> positiveProduct(llvm::ArrayRef<int64_t> values) {
  int64_t product = 1;
  for (int64_t value : values) {
    if (value <= 0 || product > std::numeric_limits<int64_t>::max() / value)
      return std::nullopt;
    product *= value;
  }
  return product;
}

riscv::ValueType repeatIndexType(mlir::Builder &builder,
                                 riscv::ValueType value) {
  auto element = mlir::dyn_cast<mlir::IntegerType>(value.getElementType());
  if (!element || element.isSignless())
    return {};
  auto indexElement = mlir::IntegerType::get(
      builder.getContext(), value.getLayout().getSew(),
      mlir::IntegerType::Unsigned);
  return riscv::ValueType::get(builder.getContext(), indexElement,
                               value.getShape(), value.getAxisIds(),
                               value.getLayout());
}

riscv::ValueType repeatedScalarSupplyType(mlir::Builder &builder,
                                          riscv::ValueType value) {
  auto layout = value.getLayout();
  if (!layout || layout.getCarrier() != "rvv" ||
      llvm::any_of(layout.getFragmentFactors().asArrayRef(),
                   [](int64_t factor) { return factor != 1; }) ||
      llvm::any_of(layout.getLocalFactors().asArrayRef(),
                   [](int64_t factor) { return factor != 1; }))
    return {};
  unsigned width = 0;
  if (auto integer = mlir::dyn_cast<mlir::IntegerType>(value.getElementType()))
    width = integer.getWidth();
  else if (auto floating =
               mlir::dyn_cast<mlir::FloatType>(value.getElementType()))
    width = floating.getWidth();
  if (!width)
    return {};
  auto scalarLayout = riscv::LayoutAttr::get(
      builder.getContext(), "scalar", value.getAxisIds(),
      layout.getTimeFactors(), layout.getLaneFactors(),
      layout.getReplicaFactors(), layout.getFragmentFactors(),
      layout.getLocalFactors(), std::max<unsigned>(8, width), 0,
      layout.getVl(), 0, layout.getValidity());
  return riscv::ValueType::get(builder.getContext(), value.getElementType(),
                               value.getShape(), value.getAxisIds(),
                               scalarLayout);
}

bool scalarRepeatOperation(mlir::Operation *operation) {
  return mlir::isa<riscv::UnaryOp, riscv::BinaryOp, riscv::CompareOp,
                   riscv::CastOp, riscv::NarrowOp, riscv::WidenOp>(operation);
}

struct ScalarRepeatUsePlan {
  llvm::SmallVector<mlir::Operation *> scalarOperations;
  llvm::SmallVector<mlir::Operation *> vectorBoundaries;
};

std::optional<ScalarRepeatUsePlan>
planScalarRepeatUses(mlir::Value root) {
  ScalarRepeatUsePlan plan;
  llvm::DenseSet<mlir::Value> scalarValues;
  llvm::DenseSet<mlir::Operation *> scalarOperations;
  llvm::DenseSet<mlir::Operation *> vectorBoundaries;
  llvm::SmallVector<mlir::Value> worklist{root};
  scalarValues.insert(root);
  for (size_t cursor = 0; cursor < worklist.size(); ++cursor) {
    mlir::Value value = worklist[cursor];
    for (mlir::Operation *user : value.getUsers()) {
      if (!scalarRepeatOperation(user) || user->getNumResults() != 1)
        return std::nullopt;
      auto result = mlir::dyn_cast<riscv::ValueType>(user->getResult(0).getType());
      if (!result)
        return std::nullopt;
      bool hasForeignVector = false;
      for (mlir::Value operand : user->getOperands()) {
        auto operandType = mlir::dyn_cast<riscv::ValueType>(operand.getType());
        if (!operandType || scalarValues.contains(operand) ||
            operandType.getLayout().getCarrier() == "scalar")
          continue;
        hasForeignVector = true;
      }
      if (hasForeignVector) {
        if (!mlir::isa<riscv::BinaryOp, riscv::CompareOp>(user) ||
            result.getLayout().getCarrier() != "rvv")
          return std::nullopt;
        if (vectorBoundaries.insert(user).second)
          plan.vectorBoundaries.push_back(user);
        continue;
      }
      if (scalarOperations.insert(user).second) {
        plan.scalarOperations.push_back(user);
        scalarValues.insert(user->getResult(0));
        worklist.push_back(user->getResult(0));
      }
    }
  }
  if (plan.vectorBoundaries.empty())
    return std::nullopt;
  return plan;
}

bool materializeScalarRepeatUse(const ScalarRepeatUsePlan &plan,
                                mlir::IRRewriter &rewriter) {
  llvm::SmallVector<riscv::ValueType> scalarTypes;
  scalarTypes.reserve(plan.scalarOperations.size());
  for (mlir::Operation *operation : plan.scalarOperations) {
    auto result = mlir::cast<riscv::ValueType>(operation->getResult(0).getType());
    auto scalarType = repeatedScalarSupplyType(rewriter, result);
    if (!scalarType)
      return false;
    scalarTypes.push_back(scalarType);
  }
  for (auto [operation, scalarType] :
       llvm::zip(plan.scalarOperations, scalarTypes)) {
    operation->getResult(0).setType(scalarType);
    operation->setAttr("leaf", riscv_internal::unselectedLeaf(rewriter));
  }
  for (mlir::Operation *operation : plan.vectorBoundaries)
    operation->setAttr("leaf", riscv_internal::unselectedLeaf(rewriter));
  return true;
}

bool canMoveReadBefore(mlir::Operation *operation) {
  return riscv::hasOnlyReadEffects(operation);
}

bool checkedAdd(int64_t lhs, int64_t rhs, int64_t &result) {
  if ((rhs > 0 && lhs > std::numeric_limits<int64_t>::max() - rhs) ||
      (rhs < 0 && lhs < std::numeric_limits<int64_t>::min() - rhs))
    return false;
  result = lhs + rhs;
  return true;
}

bool checkedSubtract(int64_t lhs, int64_t rhs, int64_t &result) {
  if ((rhs > 0 && lhs < std::numeric_limits<int64_t>::min() + rhs) ||
      (rhs < 0 && lhs > std::numeric_limits<int64_t>::max() + rhs))
    return false;
  result = lhs - rhs;
  return true;
}

bool checkedScale(int64_t value, int64_t factor, int64_t &result) {
  if (factor <= 0 || value > std::numeric_limits<int64_t>::max() / factor ||
      value < std::numeric_limits<int64_t>::min() / factor)
    return false;
  result = value * factor;
  return true;
}

std::optional<int64_t> constantInteger(mlir::Value value) {
  auto read = [](mlir::IntegerAttr integer) -> std::optional<int64_t> {
    if (!integer) return std::nullopt;
    auto type = mlir::dyn_cast<mlir::IntegerType>(integer.getType());
    const auto &bits = integer.getValue();
    if (type && type.isUnsigned())
      return bits.isIntN(63) ? std::optional<int64_t>(bits.getZExtValue()) : std::nullopt;
    return bits.isSignedIntN(64) ? std::optional<int64_t>(bits.getSExtValue()) : std::nullopt;
  };
  auto constant = value.getDefiningOp<riscv::ConstantOp>();
  if (constant) {
    auto integer = mlir::dyn_cast<mlir::IntegerAttr>(constant.getValue());
    return read(integer);
  }
  auto arithmetic = value.getDefiningOp<mlir::arith::ConstantOp>();
  if (!arithmetic)
    return std::nullopt;
  auto integer = mlir::dyn_cast<mlir::IntegerAttr>(arithmetic.getValue());
  return read(integer);
}

std::optional<int64_t> exactNonnegativeConstantImpl(mlir::Value value,
                                                   unsigned &remaining) {
  if (!remaining)
    return std::nullopt;
  --remaining;
  if (auto constant = constantInteger(value))
    return *constant >= 0 &&
                   (!value.getType().isIndex() ||
                    *constant <= std::numeric_limits<uint32_t>::max())
               ? constant : std::nullopt;
  auto addition = value.getDefiningOp<mlir::arith::AddIOp>();
  auto multiply = value.getDefiningOp<mlir::arith::MulIOp>();
  if (value.getType().isIndex() && (addition || multiply)) {
    mlir::Value lhs = addition ? addition.getLhs() : multiply.getLhs();
    mlir::Value rhs = addition ? addition.getRhs() : multiply.getRhs();
    auto a = exactNonnegativeConstantImpl(lhs, remaining);
    auto b = exactNonnegativeConstantImpl(rhs, remaining);
    if (!a || !b)
      return std::nullopt;
    int64_t result = 0;
    if (addition)
      return checkedAdd(*a, *b, result) &&
                     result <= std::numeric_limits<uint32_t>::max()
                 ? std::optional<int64_t>(result) : std::nullopt;
    if (*a == 0 || *b == 0)
      return 0;
    // Use the smaller supported XLEN bound: no intermediate index operation
    // may wrap on RV32 while appearing constant and in-bounds on RV64.
    return checkedScale(*a, *b, result) &&
                   result <= std::numeric_limits<uint32_t>::max()
               ? std::optional<int64_t>(result) : std::nullopt;
  }
  auto cast = value.getDefiningOp<riscv::CastOp>();
  if (!cast)
    return std::nullopt;
  auto integer = mlir::dyn_cast<mlir::IntegerType>(cast.getResult().getType());
  auto input = exactNonnegativeConstantImpl(cast.getInput(), remaining);
  if (!integer || integer.isSignless() || integer.getWidth() > 64 || !input)
    return std::nullopt;
  const __int128 limit = static_cast<__int128>(1)
                        << (integer.getWidth() - (integer.isSigned() ? 1 : 0));
  return *input < limit ? input : std::nullopt;
}

std::optional<int64_t> exactNonnegativeConstant(mlir::Value value) {
  unsigned remaining = 32;
  return exactNonnegativeConstantImpl(value, remaining);
}

std::optional<int64_t> contiguousIndexBase(mlir::Value indices,
                                          riscv::ValueType result) {
  auto type = mlir::dyn_cast<riscv::ValueType>(indices.getType());
  auto integer = type ? mlir::dyn_cast<mlir::IntegerType>(type.getElementType())
                      : mlir::IntegerType();
  if (!integer || !integer.isUnsigned() || integer.getWidth() > 64 ||
      type.getShape() != result.getShape() || type.getAxisIds() != result.getAxisIds() ||
      result.getShape().size() != 1 || result.getShape()[0] <= 0)
    return std::nullopt;
  mlir::Value sequence = indices;
  int64_t base = 0;
  if (auto add = indices.getDefiningOp<riscv::BinaryOp>()) {
    if (add.getKind() != "add")
      return std::nullopt;
    auto offset = exactNonnegativeConstant(add.getRhs());
    sequence = add.getLhs();
    if (!offset) {
      offset = exactNonnegativeConstant(add.getLhs());
      sequence = add.getRhs();
    }
    if (!offset)
      return std::nullopt;
    base = *offset;
  }
  auto iota = sequence.getDefiningOp<riscv::IotaOp>();
  if (!iota || iota.getResult().getType() != type ||
      iota.getStart() > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
      iota.getEnd() - iota.getStart() != static_cast<uint64_t>(result.getShape()[0]) ||
      !checkedAdd(base, static_cast<int64_t>(iota.getStart()), base))
    return std::nullopt;
  const __int128 end = static_cast<__int128>(base) + result.getShape()[0];
  if (end > (static_cast<__int128>(1) << integer.getWidth()))
    return std::nullopt;
  return base;
}

mlir::FailureOr<mlir::Value>
materializeEntryIndices(const IndexedEntryLoadPlan &plan,
                        mlir::Operation *origin, riscv::ValueType result,
                        mlir::IRRewriter &rewriter) {
  auto type = mlir::dyn_cast<riscv::ValueType>(plan.entryIndices.getType());
  mlir::Value entryIndices = plan.entryIndices;
  mlir::Type element =
      type ? type.getElementType() : plan.entryIndices.getType();
  auto integer = mlir::dyn_cast<mlir::IntegerType>(element);
  if (!element.isIndex() && (!integer || integer.isSigned()))
    return origin->emitError(
               "indexed entry relation has no unsigned scalar or shaped index type"),
           mlir::failure();
  if (plan.indexDivisor != 1) {
    mlir::TypedAttr divisor;
    if (integer)
      divisor = rewriter.getIntegerAttr(integer, plan.indexDivisor);
    else if (element.isIndex())
      divisor = rewriter.getIndexAttr(plan.indexDivisor);
    if (!divisor)
      return origin->emitError(
                 "indexed entry relation has no integer divisor type"),
             mlir::failure();
    auto constant = riscv::ConstantOp::create(rewriter,
        origin->getLoc(), element, divisor);
    auto divided = riscv::BinaryOp::create(rewriter,
        origin->getLoc(), entryIndices.getType(), entryIndices,
        constant.getResult(), "div",
        riscv_internal::unselectedLeaf(rewriter));
    riscv_internal::copyOrigin(origin, divided);
    entryIndices = divided.getResult();
  }

  if (!type)
    return entryIndices;

  auto kernel = origin->getParentOfType<riscv::KernelOp>();
  auto required = riscv_internal::projectLayout(
      rewriter, type, result.getLayout(), kernel.getTarget());
  if (!required)
    return origin->emitError(
               "indexed entry relation has no legal entry-axis projection"),
           mlir::failure();
  mlir::Type requiredType = riscv_internal::withLayout(type, required);
  if (entryIndices.getType() == requiredType)
    return entryIndices;
  auto conversion = riscv::ConvertLayoutOp::create(rewriter,
      origin->getLoc(), requiredType, entryIndices,
      riscv_internal::layoutConversion(rewriter, type.getLayout(), required),
      riscv::AccessAttr(), riscv_internal::unselectedLeaf(rewriter));
  riscv_internal::copyOrigin(origin, conversion);
  return conversion.getResult();
}

mlir::FailureOr<mlir::Value>
materializeEntryByteOffsets(mlir::Value entryIndices, int64_t entryStride,
                            mlir::Operation *origin,
                            mlir::IRRewriter &rewriter) {
  auto type = mlir::dyn_cast<riscv::ValueType>(entryIndices.getType());
  mlir::Type element = type ? type.getElementType() : entryIndices.getType();
  auto integer = mlir::dyn_cast<mlir::IntegerType>(element);
  if (entryStride <= 0 ||
      (!element.isIndex() && (!integer || integer.isSigned())))
    return origin->emitError(
               "indexed entry relation has no positive typed byte stride"),
           mlir::failure();
  if (entryStride == 1)
    return entryIndices;
  if (type && type.getLayout().getCarrier() == "rvv" && integer &&
      integer.getWidth() == 32) {
    mlir::Value extended =
        riscv_internal::stripRepresentationConversions(entryIndices);
    mlir::Operation *extension = extended.getDefiningOp();
    mlir::Value smallIndex;
    if (mlir::isa_and_nonnull<riscv::WidenOp, riscv::CastOp>(extension))
      smallIndex = extension->getOperand(0);
    auto smallType = smallIndex
                         ? mlir::dyn_cast<riscv::ValueType>(smallIndex.getType())
                         : riscv::ValueType();
    auto smallElement = smallType
                            ? mlir::dyn_cast<mlir::IntegerType>(
                                  smallType.getElementType())
                            : mlir::IntegerType();
    auto range = riscv_internal::integerRange(entryIndices);
    auto target = origin->getParentOfType<riscv::KernelOp>().getTarget();
    if (smallType && smallElement && smallElement.isUnsigned() &&
        (smallElement.getWidth() == 8 || smallElement.getWidth() == 16) &&
        smallType.getLayout().getCarrier() == "rvv" &&
        smallType.getShape() == type.getShape() &&
        smallType.getAxisIds() == type.getAxisIds() &&
        range && range->minimum >= 0 &&
        entryStride <= std::numeric_limits<uint16_t>::max() &&
        range->maximum <= std::numeric_limits<uint16_t>::max() / entryStride &&
        llvm::is_contained(target.getSupportedSEW().asArrayRef(), 16)) {
      auto indexElement = mlir::IntegerType::get(
          rewriter.getContext(), 16, mlir::IntegerType::Unsigned);
      auto indexType = riscv::ValueType::get(
          rewriter.getContext(), indexElement, type.getShape(), type.getAxisIds(),
          type.getLayout());
      auto layout = riscv_internal::projectLayout(
          rewriter, indexType, type.getLayout(), target);
      auto inputLayout = layout ? riscv_internal::projectLayout(
                                      rewriter, smallType, layout, target)
                                : riscv::LayoutAttr();
      if (layout && inputLayout && riscv::supportsRVVLayout(target, layout) &&
          riscv::supportsRVVLayout(target, inputLayout)) {
        indexType = mlir::cast<riscv::ValueType>(
            riscv_internal::withLayout(indexType, layout));
        if (smallType.getLayout() != inputLayout) {
          auto converted = riscv::ConvertLayoutOp::create(rewriter,
              origin->getLoc(),
              riscv_internal::withLayout(smallType, inputLayout), smallIndex,
              riscv_internal::layoutConversion(
                  rewriter, smallType.getLayout(), inputLayout),
              riscv::AccessAttr(), riscv_internal::unselectedLeaf(rewriter));
          riscv_internal::copyOrigin(origin, converted);
          smallIndex = converted.getResult();
        }
        // Select the extension at its proven byte-offset width, without
        // appending a narrowing instruction to a wider computation chain.
        if (smallElement.getWidth() == 8) {
          auto widened = riscv::WidenOp::create(rewriter,
              origin->getLoc(), indexType, smallIndex,
              riscv_internal::unselectedLeaf(rewriter));
          riscv_internal::copyOrigin(origin, widened);
          smallIndex = widened.getResult();
        }
        entryIndices = smallIndex;
        type = indexType;
        integer = indexElement;
        element = indexElement;
      }
    }
  }
  const bool powerOfTwo = (entryStride & (entryStride - 1)) == 0;
  int64_t immediate = entryStride;
  if (powerOfTwo) {
    immediate = 0;
    for (int64_t value = entryStride; value > 1; value >>= 1)
      ++immediate;
  }
  mlir::TypedAttr stride;
  if (integer) {
    if (integer.getWidth() < 63) {
      const int64_t maximum = (int64_t{1} << integer.getWidth()) - 1;
      if (entryStride > maximum ||
          (powerOfTwo && immediate >= integer.getWidth()))
        return origin->emitError(
                   "indexed entry byte stride is not representable by its selected unsigned carrier"),
               mlir::failure();
    }
    stride = rewriter.getIntegerAttr(integer, immediate);
  } else if (element.isIndex())
    stride = rewriter.getIndexAttr(immediate);
  if (!stride)
    return origin->emitError(
               "indexed entry relation has no integer byte-offset type"),
           mlir::failure();
  auto constant = riscv::ConstantOp::create(rewriter,
      origin->getLoc(), element, stride);
  auto offsets = riscv::BinaryOp::create(rewriter,
      origin->getLoc(), entryIndices.getType(), entryIndices,
      constant.getResult(),
      powerOfTwo ? "shl" : "mul",
      riscv_internal::unselectedLeaf(rewriter));
  riscv_internal::copyOrigin(origin, offsets);
  return offsets.getResult();
}

std::optional<int64_t> entryByteStride(const IndexedEntryLoadPlan &plan,
                                       riscv::ValueType result) {
  const unsigned bits =
      riscv_internal::logicalBitWidth(result.getElementType());
  int64_t bytes = 0;
  if (!bits || bits % 8 ||
      !checkedScale(plan.entryStride, static_cast<int64_t>(bits / 8), bytes))
    return std::nullopt;
  return bytes;
}

bool supportsIndexedEntryLoad(const IndexedEntryLoadPlan &plan,
                              mlir::Type entryIndices,
                              riscv::ValueType result, int64_t alignment,
                              int64_t bitOffset) {
  if (result.getLayout().getCarrier() != "rvv")
    return false;
  auto entryType = mlir::dyn_cast<riscv::ValueType>(entryIndices);
  mlir::Type indexElement =
      entryType ? entryType.getElementType() : entryIndices;
  auto index = mlir::dyn_cast<mlir::IntegerType>(indexElement);
  if (!indexElement.isIndex() && (!index || index.isSigned()))
    return false;
  const unsigned payloadBits =
      riscv_internal::logicalBitWidth(result.getElementType());
  // Indexed-entry loads address complete storage elements.  A logical
  // sub-byte payload has no exact byte stride here and must stay with the
  // grouped/layered or joined storage owner instead of entering this path.
  if (!payloadBits || payloadBits % 8)
    return false;
  if (bitOffset % 8)
    return false;
  const uint64_t packedBits =
      payloadBits * static_cast<uint64_t>(plan.payloadExtent);
  auto resultAxes = result.getAxisIds().asArrayRef();
  auto payload = llvm::find(resultAxes, plan.payloadAxis);
  if (payload == resultAxes.end())
    return false;
  const size_t payloadPosition =
      static_cast<size_t>(payload - resultAxes.begin());
  auto layout = result.getLayout();
  const bool completePayloadLane =
      plan.payloadExtent > 0 &&
      layout.getTimeFactors()[payloadPosition] == 1 &&
      layout.getLaneFactors()[payloadPosition] == plan.payloadExtent &&
      layout.getReplicaFactors()[payloadPosition] == 1 &&
      layout.getFragmentFactors()[payloadPosition] == 1 &&
      layout.getLocalFactors()[payloadPosition] == 1;
  if (!completePayloadLane)
    return false;
  if (!entryType || entryType.getLayout().getCarrier() == "scalar")
    return true;
  if (entryType.getLayout().getCarrier() != "rvv")
    return false;
  return index && !index.isSigned() &&
         (index.getWidth() == 16 || index.getWidth() == 32 ||
          index.getWidth() == 64) &&
         payloadBits > 0 && plan.payloadExtent > 0 &&
         (packedBits == 32 || packedBits == 64) &&
         plan.entryStride == plan.payloadExtent &&
         bitOffset % packedBits == 0 &&
         alignment >= static_cast<int64_t>(packedBits / 8);
}

bool isSingleScalarCoordinate(mlir::Value value) {
  if (mlir::isa<mlir::IntegerType, mlir::IndexType>(value.getType()))
    return true;
  auto physical = mlir::dyn_cast<riscv::ValueType>(value.getType());
  if (!physical)
    return false;
  auto layout = physical.getLayout();
  auto time = riscv_internal::staticProduct(layout.getTimeFactors().asArrayRef());
  auto lanes = riscv_internal::staticProduct(layout.getLaneFactors().asArrayRef());
  auto replicas =
      riscv_internal::staticProduct(layout.getReplicaFactors().asArrayRef());
  auto fragments =
      riscv_internal::staticProduct(layout.getFragmentFactors().asArrayRef());
  auto local = riscv_internal::staticProduct(layout.getLocalFactors().asArrayRef());
  return layout.getCarrier() == "scalar" && time && *time == 1 && lanes &&
         *lanes == 1 && replicas && *replicas == 1 && fragments &&
         *fragments == 1 && local && *local == 1;
}

mlir::Value stripEntryIndexConversions(mlir::Value value) {
  while (true) {
    if (auto conversion = value.getDefiningOp<riscv::ConvertLayoutOp>()) {
      value = conversion.getInput();
      continue;
    }
    if (auto cast = value.getDefiningOp<riscv::CastOp>()) {
      value = cast.getInput();
      continue;
    }
    if (auto narrow = value.getDefiningOp<riscv::NarrowOp>()) {
      value = narrow.getInput();
      continue;
    }
    if (auto widen = value.getDefiningOp<riscv::WidenOp>()) {
      value = widen.getInput();
      continue;
    }
    if (auto broadcast = value.getDefiningOp<riscv::RVVAxisBroadcastOp>()) {
      value = broadcast.getInput();
      continue;
    }
    return value;
  }
}

mlir::FailureOr<mlir::Value>
materializeScalarAffineComponent(mlir::Value value, mlir::Operation *origin,
                                 mlir::IRRewriter &rewriter,
                                 unsigned depth = 0) {
  if (depth > 24)
    return mlir::failure();
  // A one-element shaped coordinate still owns its logical axes.  Only an
  // axis-free scalar is already a base; shaped affine expressions must be
  // projected below even when their current issue window has extent one.
  if (mlir::isa<mlir::IntegerType, mlir::IndexType>(value.getType()))
    return value;

  auto physical = mlir::dyn_cast<riscv::ValueType>(value.getType());
  if (!physical)
    return mlir::failure();
  mlir::Type scalarType = physical.getElementType();
  auto makeConstant = [&](int64_t integer) -> mlir::FailureOr<mlir::Value> {
    mlir::TypedAttr attribute;
    if (auto type = mlir::dyn_cast<mlir::IntegerType>(scalarType))
      attribute = rewriter.getIntegerAttr(type, integer);
    else if (scalarType.isIndex())
      attribute = rewriter.getIndexAttr(integer);
    if (!attribute)
      return mlir::failure();
    auto constant = riscv::ConstantOp::create(rewriter, origin->getLoc(),
                                                        scalarType, attribute);
    riscv_internal::copyOrigin(origin, constant);
    return constant.getResult();
  };
  auto recurse = [&](mlir::Value operand) {
    return materializeScalarAffineComponent(operand, origin, rewriter,
                                            depth + 1);
  };

  if (auto constant = constantInteger(value))
    return makeConstant(*constant);
  if (auto iota = value.getDefiningOp<riscv::IotaOp>())
    return makeConstant(iota.getStart());
  if (auto conversion = value.getDefiningOp<riscv::ConvertLayoutOp>())
    return recurse(conversion.getInput());
  if (auto rename = value.getDefiningOp<riscv::ReshapeOp>()) {
    auto input = rename.getInput().getType();
    if (input.getShape() == physical.getShape() &&
        llvm::equal(rename.getOrder(), input.getAxisIds().asArrayRef()))
      return recurse(rename.getInput());
    return mlir::failure();
  }
  if (auto broadcast = value.getDefiningOp<riscv::RVVAxisBroadcastOp>())
    return recurse(broadcast.getInput());
  if (auto materialize = value.getDefiningOp<riscv::RegisterMaterializeOp>())
    return recurse(materialize.getInput());

  if (auto cast = value.getDefiningOp<riscv::CastOp>()) {
    auto input = recurse(cast.getInput());
    if (mlir::failed(input))
      return mlir::failure();
    if ((*input).getType() == scalarType)
      return *input;
    auto scalar = riscv::CastOp::create(rewriter,
        origin->getLoc(), scalarType, *input,
        riscv_internal::unselectedLeaf(rewriter));
    riscv_internal::copyOrigin(origin, scalar);
    return scalar.getResult();
  }
  if (auto widen = value.getDefiningOp<riscv::WidenOp>()) {
    auto input = recurse(widen.getInput());
    if (mlir::failed(input))
      return mlir::failure();
    if ((*input).getType() == scalarType)
      return *input;
    auto scalar = riscv::WidenOp::create(rewriter,
        origin->getLoc(), scalarType, *input,
        riscv_internal::unselectedLeaf(rewriter));
    riscv_internal::copyOrigin(origin, scalar);
    return scalar.getResult();
  }
  if (auto narrow = value.getDefiningOp<riscv::NarrowOp>()) {
    auto input = recurse(narrow.getInput());
    if (mlir::failed(input))
      return mlir::failure();
    if ((*input).getType() == scalarType)
      return *input;
    auto scalar = riscv::NarrowOp::create(rewriter,
        origin->getLoc(), scalarType, *input, narrow.getRounding(),
        narrow.getSaturate(), riscv_internal::unselectedLeaf(rewriter));
    riscv_internal::copyOrigin(origin, scalar);
    return scalar.getResult();
  }
  if (auto binary = value.getDefiningOp<riscv::BinaryOp>()) {
    if (binary.getKind() != "add" && binary.getKind() != "sub" &&
        binary.getKind() != "mul")
      return mlir::failure();
    auto lhs = recurse(binary.getLhs());
    auto rhs = recurse(binary.getRhs());
    if (mlir::failed(lhs) || mlir::failed(rhs))
      return mlir::failure();
    auto scalar = riscv::BinaryOp::create(rewriter,
        origin->getLoc(), scalarType, *lhs, *rhs, binary.getKind(),
        riscv_internal::unselectedLeaf(rewriter));
    riscv_internal::copyOrigin(origin, scalar);
    return scalar.getResult();
  }
  return mlir::failure();
}

std::optional<UnitEntryWindowPlan>
materializeUnitEntryWindowBase(mlir::Value entryIndices,
                               riscv::ValueType result, int64_t payloadAxis,
                               int64_t payloadExtent, int64_t entryStride,
                               mlir::Operation *origin,
                               mlir::IRRewriter &rewriter) {
  auto entryType = mlir::dyn_cast<riscv::ValueType>(entryIndices.getType());
  auto resultAxes = result.getAxisIds().asArrayRef();
  auto resultShape = result.getShape().asArrayRef();
  if (!entryType || entryType.getAxisIds().empty() ||
      entryType.getAxisIds().size() != entryType.getShape().size() ||
      llvm::any_of(entryType.getShape().asArrayRef(),
                   [](int64_t extent) { return extent <= 0; }) ||
      entryStride != payloadExtent ||
      resultAxes.size() < entryType.getAxisIds().size() + 1 ||
      resultAxes.back() != payloadAxis || resultShape.back() != payloadExtent)
    return std::nullopt;
  const size_t entryBegin =
      resultAxes.size() - entryType.getAxisIds().size() - 1;
  if (!llvm::equal(resultAxes.slice(entryBegin, entryType.getAxisIds().size()),
                   entryType.getAxisIds().asArrayRef()) ||
      !llvm::equal(resultShape.slice(entryBegin, entryType.getShape().size()),
                   entryType.getShape().asArrayRef()))
    return std::nullopt;

  mlir::Value expression =
      riscv_internal::stripRepresentationConversions(entryIndices);
  int64_t divisor = 1;
  if (auto division = expression.getDefiningOp<riscv::BinaryOp>();
      division && division.getKind() == "div") {
    auto constant = constantInteger(division.getRhs());
    if (!constant || *constant <= 0)
      return std::nullopt;
    divisor = *constant;
    expression = division.getLhs();
  }
  auto affine = analyzeReplicaAffineIndex(expression);
  auto scalarBase =
      materializeScalarAffineComponent(expression, origin, rewriter);
  if (!affine || mlir::failed(scalarBase) ||
      affine->axisCoefficients.size() != entryType.getAxisIds().size() ||
      !riscv_internal::knownMultipleOf(*scalarBase, divisor))
    return std::nullopt;
  int64_t expectedCoefficient = divisor;
  for (int64_t position =
           static_cast<int64_t>(entryType.getAxisIds().size()) - 1;
       position >= 0; --position) {
    const size_t ordinal = static_cast<size_t>(position);
    if (affine->axisCoefficients.lookup(entryType.getAxisIds()[ordinal]) !=
        expectedCoefficient)
      return std::nullopt;
    if (!checkedScale(expectedCoefficient, entryType.getShape()[ordinal],
                      expectedCoefficient))
      return std::nullopt;
  }
  if (divisor != 1) {
    mlir::Type type = (*scalarBase).getType();
    mlir::TypedAttr divisorValue;
    if (auto integer = mlir::dyn_cast<mlir::IntegerType>(type))
      divisorValue = rewriter.getIntegerAttr(integer, divisor);
    else if (type.isIndex())
      divisorValue = rewriter.getIndexAttr(divisor);
    if (!divisorValue)
      return std::nullopt;
    auto constant = riscv::ConstantOp::create(rewriter,
        origin->getLoc(), type, divisorValue);
    auto divided = riscv::BinaryOp::create(rewriter,
        origin->getLoc(), type, *scalarBase, constant.getResult(), "div",
        riscv_internal::unselectedLeaf(rewriter));
    riscv_internal::copyOrigin(origin, divided);
    scalarBase = divided.getResult();
  }
  return UnitEntryWindowPlan{
      *scalarBase,
      llvm::SmallVector<int64_t>(entryType.getAxisIds().asArrayRef().begin(),
                                 entryType.getAxisIds().asArrayRef().end()),
      llvm::SmallVector<int64_t>(entryType.getShape().asArrayRef().begin(),
                                 entryType.getShape().asArrayRef().end())};
}

bool supportsUnitEntryWindowLayout(riscv::ValueType result,
                                   size_t retainedAxes,
                                   llvm::ArrayRef<int64_t> entryAxes,
                                   llvm::ArrayRef<int64_t> entryExtents,
                                   int64_t payloadAxis,
                                   int64_t payloadExtent) {
  auto axes = result.getAxisIds().asArrayRef();
  auto shape = result.getShape().asArrayRef();
  const unsigned elementBits =
      riscv_internal::logicalBitWidth(result.getElementType());
  if (!elementBits || elementBits % 8 ||
      result.getLayout().getCarrier() != "rvv" ||
      entryAxes.empty() || entryAxes.size() != entryExtents.size() ||
      axes.size() != retainedAxes + entryAxes.size() + 1 ||
      shape.size() != axes.size() ||
      !llvm::equal(axes.slice(retainedAxes, entryAxes.size()), entryAxes) ||
      !llvm::equal(shape.slice(retainedAxes, entryExtents.size()),
                   entryExtents) ||
      axes.back() != payloadAxis || shape.back() != payloadExtent)
    return false;
  auto layout = result.getLayout();
  for (size_t position = 0; position < retainedAxes; ++position)
    if (layout.getTimeFactors()[position] != 1 ||
        layout.getLaneFactors()[position] != 1 ||
        layout.getFragmentFactors()[position] != 1 ||
        layout.getLocalFactors()[position] != 1)
      return false;
  llvm::SmallVector<int64_t> extents(entryExtents.begin(), entryExtents.end());
  extents.push_back(payloadExtent);
  bool striped = false;
  int64_t precedingLaneSpan = 1;
  for (size_t offset = 0; offset < extents.size(); ++offset) {
    const size_t position = retainedAxes + offset;
    const int64_t time = layout.getTimeFactors()[position];
    const int64_t lane = layout.getLaneFactors()[position];
    if (time <= 0 || lane <= 0 || layout.getReplicaFactors()[position] != 1 ||
        layout.getFragmentFactors()[position] != 1 ||
        layout.getLocalFactors()[position] != 1)
      return false;
    if (time == 1) {
      if (lane != extents[offset])
        return false;
    } else {
      // One outer entry coordinate may be striped through issue time.  It must
      // be the primary lane coordinate; every inner entry/payload coordinate
      // remains fully contiguous inside the same unit load.
      if (striped || precedingLaneSpan != 1 || lane <= 1 ||
          time > std::numeric_limits<int64_t>::max() / lane ||
          time * lane != extents[offset])
        return false;
      striped = true;
    }
    if (precedingLaneSpan > std::numeric_limits<int64_t>::max() / lane)
      return false;
    precedingLaneSpan *= lane;
  }
  return true;
}

llvm::StringRef bitmaskWindowAccessForm(riscv::FieldOp field) {
  auto encoding = mlir::dyn_cast<kernel::EncodingType>(
      riscv_internal::logicalElement(field.getOwner().getType()));
  return encoding && riscv_internal::interleaveRows(field, encoding) > 1
             ? "strided" : "unit";
}

bool supportsBitmaskWindowLayout(riscv::FieldOp field,
                                 riscv::ValueType result,
                                 size_t retainedAxes,
                                 llvm::ArrayRef<int64_t> windowAxes,
                                 llvm::ArrayRef<int64_t> windowExtents) {
  auto element = mlir::dyn_cast<mlir::IntegerType>(result.getElementType());
  auto facts = field ? riscv_internal::fieldFacts(field)
                     : riscv_internal::FieldFacts();
  auto axes = result.getAxisIds().asArrayRef();
  auto shape = result.getShape().asArrayRef();
  auto elements = positiveProduct(windowExtents);
  if (!field || !element || element.isSigned() || element.getWidth() != 1 ||
      result.getLayout().getCarrier() != "rvv" || windowAxes.empty() ||
      windowAxes.size() != windowExtents.size() || !elements ||
      facts.mapping != "grouped_layered" || facts.group <= 0 ||
      facts.layer != 1 || facts.group != facts.layer * 8 ||
      facts.order != "lo_first" || facts.bitOffset % 8 ||
      (bitmaskWindowAccessForm(field) == "strided" && facts.chunkBytes != 1) ||
      *elements % facts.group ||
      axes.size() != retainedAxes + windowAxes.size() ||
      shape.size() != axes.size() ||
      !llvm::equal(axes.drop_front(retainedAxes), windowAxes) ||
      !llvm::equal(shape.drop_front(retainedAxes), windowExtents))
    return false;
  auto layout = result.getLayout();
  for (size_t position = 0; position < retainedAxes; ++position)
    if (layout.getTimeFactors()[position] != 1 ||
        layout.getLaneFactors()[position] != 1 ||
        layout.getFragmentFactors()[position] != 1 ||
        layout.getLocalFactors()[position] != 1)
      return false;
  for (size_t offset = 0; offset < windowExtents.size(); ++offset) {
    const size_t position = retainedAxes + offset;
    const int64_t time = layout.getTimeFactors()[position];
    const int64_t lane = layout.getLaneFactors()[position];
    const int64_t replica = layout.getReplicaFactors()[position];
    if (time <= 0 || lane <= 0 || replica <= 0 ||
        time > std::numeric_limits<int64_t>::max() / lane ||
        time * lane > std::numeric_limits<int64_t>::max() / replica ||
        time * lane * replica != windowExtents[offset] ||
        layout.getFragmentFactors()[position] != 1 ||
        layout.getLocalFactors()[position] != 1)
      return false;
  }
  return true;
}

riscv::ValueType separateBitmaskWindowAxes(
    mlir::Builder &builder, riscv::ValueType result, int64_t recordAxis,
    size_t retainedAxes, llvm::SmallVectorImpl<int64_t> &windowAxes,
    int64_t &nextAxis) {
  // A single source-axis window replaces that axis directly. Only a split
  // window needs private axes disjoint from the retained record coordinates.
  if (windowAxes.size() == 1 && windowAxes.front() == recordAxis)
    return result;
  auto axes = llvm::to_vector(result.getAxisIds().asArrayRef());
  bool renamed = false;
  for (auto [offset, axis] : llvm::enumerate(windowAxes)) {
    if (axis != recordAxis)
      continue;
    const int64_t privateAxis = nextAxis++;
    windowAxes[offset] = privateAxis;
    axes[retainedAxes + offset] = privateAxis;
    renamed = true;
  }
  if (!renamed)
    return result;
  auto ids = builder.getDenseI64ArrayAttr(axes);
  auto layout = result.getLayout();
  auto renamedLayout = riscv::LayoutAttr::get(
      builder.getContext(), layout.getCarrier(), ids, layout.getTimeFactors(),
      layout.getLaneFactors(), layout.getReplicaFactors(),
      layout.getFragmentFactors(), layout.getLocalFactors(), layout.getSew(),
      layout.getLmulEighths(), layout.getVl(), layout.getRegisterGroups(),
      layout.getValidity(), layout.getReplicaGroup());
  return riscv::ValueType::get(builder.getContext(), result.getElementType(),
                               result.getShape(), ids, renamedLayout);
}

std::optional<riscv::ValueType>
byteAlignedBitmaskLoadType(riscv::ValueType result,
                           llvm::ArrayRef<int64_t> windowAxes,
                           llvm::ArrayRef<int64_t> windowExtents,
                           const riscv_internal::FieldFacts &facts,
                           riscv::TargetAttr target, mlir::Builder &builder) {
  if (!target || windowAxes.empty() ||
      windowAxes.size() != windowExtents.size() || facts.group <= 0 ||
      facts.layer != 1)
    return std::nullopt;

  auto byteAligned = [&](riscv::ValueType candidate) {
    auto offsets = riscv::bitmaskWindowPartOffsets(
        candidate, windowAxes, windowExtents);
    return offsets && llvm::all_of(*offsets, [](int64_t offset) {
             return offset >= 0 && offset % 8 == 0;
           });
  };
  if (byteAligned(result))
    return result;

  llvm::SmallVector<size_t> positions;
  for (auto [axis, extent] : llvm::zip(windowAxes, windowExtents)) {
    auto found = llvm::find(result.getAxisIds().asArrayRef(), axis);
    if (extent <= 0 || found == result.getAxisIds().asArrayRef().end())
      return std::nullopt;
    const size_t position = static_cast<size_t>(
        found - result.getAxisIds().asArrayRef().begin());
    if (result.getShape()[position] != extent)
      return std::nullopt;
    positions.push_back(position);
  }

  llvm::SmallVector<int64_t> time(
      result.getLayout().getTimeFactors().asArrayRef());
  llvm::SmallVector<int64_t> lane(
      result.getLayout().getLaneFactors().asArrayRef());
  auto replicas = positiveProduct(
      result.getLayout().getReplicaFactors().asArrayRef());
  const int64_t sew = result.getLayout().getSew();
  if (!replicas || sew <= 0 || target.getVlenBits() <= 0)
    return std::nullopt;

  auto build = [&]() -> std::optional<riscv::ValueType> {
    auto lanes = positiveProduct(lane);
    int64_t laneBits = 0;
    int64_t lmulNumerator = 0;
    if (!lanes || !checkedScale(*lanes, sew, laneBits) ||
        !checkedScale(laneBits, 8, lmulNumerator) ||
        lmulNumerator % target.getVlenBits())
      return std::nullopt;
    const int64_t lmul = lmulNumerator / target.getVlenBits();
    if (!llvm::is_contained(target.getLegalLMULEighths().asArrayRef(), lmul))
      return std::nullopt;
    int64_t groups = 0;
    if (!checkedScale(std::max<int64_t>(1, (lmul + 7) / 8), *replicas,
                      groups))
      return std::nullopt;
    auto layout = riscv::LayoutAttr::get(
        builder.getContext(), "rvv", result.getAxisIds(),
        builder.getDenseI64ArrayAttr(time), builder.getDenseI64ArrayAttr(lane),
        result.getLayout().getReplicaFactors(),
        result.getLayout().getFragmentFactors(),
        result.getLayout().getLocalFactors(), sew, lmul, *lanes, groups,
        result.getLayout().getValidity());
    if (!riscv::supportsRVVLayout(target, layout))
      return std::nullopt;
    return riscv::ValueType::get(builder.getContext(), result.getElementType(),
                                result.getShape(), result.getAxisIds(), layout);
  };

  // A unit mask load requires its lane coordinates to be one contiguous
  // interval in logical storage order. Move the consumer's lane width onto the
  // innermost window suffix, trying the original width before narrower divisors.
  // This exchanges lane and issue-time ownership without increasing
  // simultaneous register pressure. Only if no non-widening relation exists do
  // the candidates below absorb additional issue-time coordinates.
  auto tryContiguousLaneWidth = [&](int64_t requestedLanes)
      -> std::optional<riscv::ValueType> {
    if (requestedLanes <= 0)
      return std::nullopt;
    llvm::SmallVector<int64_t> contiguousTime(time);
    llvm::SmallVector<int64_t> contiguousLane(lane);
    int64_t remainingLanes = requestedLanes;
    bool representable = true;
    for (int64_t ordinal = static_cast<int64_t>(positions.size()) - 1;
         ordinal >= 0; --ordinal) {
      const size_t position = positions[static_cast<size_t>(ordinal)];
      const int64_t extent = windowExtents[static_cast<size_t>(ordinal)];
      const int64_t replica = result.getLayout().getReplicaFactors()[position];
      if (replica <= 0 || extent <= 0 || extent % replica) {
        representable = false;
        break;
      }
      const int64_t available = extent / replica;
      int64_t selectedLane = 1;
      if (remainingLanes > 1) {
        if (remainingLanes >= available) {
          if (remainingLanes % available) {
            representable = false;
            break;
          }
          selectedLane = available;
          remainingLanes /= available;
        } else {
          if (available % remainingLanes) {
            representable = false;
            break;
          }
          selectedLane = remainingLanes;
          remainingLanes = 1;
        }
      }
      contiguousLane[position] = selectedLane;
      contiguousTime[position] = available / selectedLane;
    }
    representable &= remainingLanes == 1;
    if (!representable)
      return std::nullopt;
    std::swap(time, contiguousTime);
    std::swap(lane, contiguousLane);
    auto candidate = build();
    std::swap(time, contiguousTime);
    std::swap(lane, contiguousLane);
    return candidate && byteAligned(*candidate) ? candidate : std::nullopt;
  };
  auto originalLanes = positiveProduct(lane);
  if (originalLanes) {
    // Prefer the widest contiguous divisor that does not exceed the consumer's
    // lane carrier. Narrowing creates more issue parts but never increases the
    // live RVV group width; widening is considered only by the fallback below.
    for (int64_t candidateLanes = *originalLanes; candidateLanes >= 1;
         --candidateLanes) {
      if (*originalLanes % candidateLanes)
        continue;
      if (auto candidate = tryContiguousLaneWidth(candidateLanes))
        return candidate;
    }
  }

  // A bitmask instruction starts at a byte address.  Absorb only as much of
  // the innermost issue-time decomposition into lanes as is necessary to make
  // every physical part begin on a byte boundary.  This is a storage-geometry
  // legality rule; the consumer layout remains connected by an explicit
  // conversion below.
  for (size_t position : llvm::reverse(positions)) {
    const int64_t originalTime = time[position];
    if (originalTime <= 1 || lane[position] <= 0)
      continue;
    for (int64_t factor = 2; factor <= originalTime; ++factor) {
      if (originalTime % factor)
        continue;
      llvm::SmallVector<int64_t> candidateTime(time);
      llvm::SmallVector<int64_t> candidateLane(lane);
      if (!checkedScale(candidateLane[position], factor,
                        candidateLane[position]))
        continue;
      candidateTime[position] /= factor;
      std::swap(time, candidateTime);
      std::swap(lane, candidateLane);
      auto candidate = build();
      std::swap(time, candidateTime);
      std::swap(lane, candidateLane);
      if (candidate && byteAligned(*candidate))
        return candidate;
    }
    if (!checkedScale(lane[position], originalTime, lane[position]))
      return std::nullopt;
    time[position] = 1;
  }
  auto candidate = build();
  return candidate && byteAligned(*candidate) ? candidate : std::nullopt;
}

std::optional<AffineWindowPlan>
materializeAffineWindowBase(mlir::Value index, riscv::ValueType result,
                            size_t retainedAxes, int64_t baseDivisor,
                            int64_t baseMultiplier, mlir::Operation *origin,
                            mlir::IRRewriter &rewriter) {
  auto indexType = mlir::dyn_cast<riscv::ValueType>(index.getType());
  auto resultAxes = result.getAxisIds().asArrayRef();
  auto resultShape = result.getShape().asArrayRef();
  if (!indexType || indexType.getAxisIds().empty() || baseDivisor <= 0 ||
      baseMultiplier <= 0 ||
      indexType.getAxisIds().size() != indexType.getShape().size() ||
      resultAxes.size() != retainedAxes + indexType.getAxisIds().size() ||
      !llvm::equal(resultAxes.drop_front(retainedAxes),
                   indexType.getAxisIds().asArrayRef()) ||
      !llvm::equal(resultShape.drop_front(retainedAxes),
                   indexType.getShape().asArrayRef()))
    return std::nullopt;

  mlir::Value expression = stripEntryIndexConversions(index);
  auto affine = analyzeReplicaAffineIndex(expression);
  if (!affine ||
      affine->axisCoefficients.size() != indexType.getAxisIds().size())
    return std::nullopt;
  int64_t coefficient = 1;
  for (int64_t position =
           static_cast<int64_t>(indexType.getAxisIds().size()) - 1;
       position >= 0; --position) {
    const size_t ordinal = static_cast<size_t>(position);
    if (affine->axisCoefficients.lookup(indexType.getAxisIds()[ordinal]) !=
        coefficient)
      return std::nullopt;
    if (!checkedScale(coefficient, indexType.getShape()[ordinal], coefficient))
      return std::nullopt;
  }

  auto scalarBase =
      materializeScalarAffineComponent(expression, origin, rewriter);
  if (mlir::failed(scalarBase) ||
      !riscv_internal::knownMultipleOf(*scalarBase, baseDivisor))
    return std::nullopt;
  // Address scaling is not finite-width payload arithmetic. In particular a
  // 256-element record divisor cannot be represented by a U8 gather index.
  // Preserve the computed base, then widen before introducing storage strides.
  if (!(*scalarBase).getType().isIndex()) {
    auto addressBase = riscv::CastOp::create(
        rewriter, origin->getLoc(), rewriter.getIndexType(), *scalarBase,
        riscv_internal::unselectedLeaf(rewriter));
    riscv_internal::copyOrigin(origin, addressBase);
    scalarBase = addressBase.getResult();
  }
  if (baseDivisor != 1) {
    mlir::TypedAttr divisor;
    if (auto integer =
            mlir::dyn_cast<mlir::IntegerType>((*scalarBase).getType()))
      divisor = rewriter.getIntegerAttr(integer, baseDivisor);
    else if ((*scalarBase).getType().isIndex())
      divisor = rewriter.getIndexAttr(baseDivisor);
    if (!divisor)
      return std::nullopt;
    auto constant = riscv::ConstantOp::create(rewriter,
        origin->getLoc(), (*scalarBase).getType(), divisor);
    auto divided = riscv::BinaryOp::create(rewriter,
        origin->getLoc(), (*scalarBase).getType(), *scalarBase,
        constant.getResult(), "div", riscv_internal::unselectedLeaf(rewriter));
    riscv_internal::copyOrigin(origin, divided);
    scalarBase = divided.getResult();
  }
  if (baseMultiplier != 1) {
    mlir::TypedAttr multiplier;
    if (auto integer =
            mlir::dyn_cast<mlir::IntegerType>((*scalarBase).getType()))
      multiplier = rewriter.getIntegerAttr(integer, baseMultiplier);
    else if ((*scalarBase).getType().isIndex())
      multiplier = rewriter.getIndexAttr(baseMultiplier);
    if (!multiplier)
      return std::nullopt;
    auto constant = riscv::ConstantOp::create(rewriter,
        origin->getLoc(), (*scalarBase).getType(), multiplier);
    auto multiplied = riscv::BinaryOp::create(rewriter,
        origin->getLoc(), (*scalarBase).getType(), *scalarBase,
        constant.getResult(), "mul", riscv_internal::unselectedLeaf(rewriter));
    riscv_internal::copyOrigin(origin, multiplied);
    scalarBase = multiplied.getResult();
  }
  auto indexAxes = indexType.getAxisIds().asArrayRef();
  auto indexShape = indexType.getShape().asArrayRef();
  return AffineWindowPlan{
      *scalarBase,
      llvm::SmallVector<int64_t>(indexAxes.begin(), indexAxes.end()),
      llvm::SmallVector<int64_t>(indexShape.begin(), indexShape.end())};
}

std::optional<UnitEntryWindowPlan>
materializeAffineUnitWindowBase(mlir::Value index, riscv::ValueType result,
                                size_t retainedAxes, mlir::Operation *origin,
                                mlir::IRRewriter &rewriter) {
  auto indexType = mlir::dyn_cast<riscv::ValueType>(index.getType());
  if (!indexType || indexType.getShape().size() < 2)
    return std::nullopt;
  const int64_t payloadExtent = indexType.getShape().asArrayRef().back();
  auto window = materializeAffineWindowBase(
      index, result, retainedAxes, payloadExtent, 1, origin, rewriter);
  if (!window)
    return std::nullopt;
  llvm::ArrayRef<int64_t> axes(window->axes);
  llvm::ArrayRef<int64_t> extents(window->extents);
  return UnitEntryWindowPlan{
      window->base,
      llvm::SmallVector<int64_t>(axes.drop_back().begin(),
                                 axes.drop_back().end()),
      llvm::SmallVector<int64_t>(extents.drop_back().begin(),
                                 extents.drop_back().end())};
}

bool combineReplicaAffine(ReplicaAffineIndex &result,
                          const ReplicaAffineIndex &other, bool subtract) {
  if (subtract ? !checkedSubtract(result.constant, other.constant,
                                  result.constant)
               : !checkedAdd(result.constant, other.constant, result.constant))
    return false;
  for (const auto &[axis, coefficient] : other.axisCoefficients) {
    int64_t updated = result.axisCoefficients.lookup(axis);
    if (subtract ? !checkedSubtract(updated, coefficient, updated)
                 : !checkedAdd(updated, coefficient, updated))
      return false;
    if (updated)
      result.axisCoefficients[axis] = updated;
    else
      result.axisCoefficients.erase(axis);
  }
  if (other.dynamicMultiple) {
    if (!result.dynamicMultiple)
      result.dynamicMultiple = other.dynamicMultiple;
    else
      result.dynamicMultiple =
          std::gcd(result.dynamicMultiple, other.dynamicMultiple);
  }
  return true;
}

std::optional<ReplicaAffineIndex>
analyzeReplicaAffineIndex(mlir::Value value, unsigned depth) {
  if (depth > 24)
    return std::nullopt;
  if (auto conversion = value.getDefiningOp<riscv::ConvertLayoutOp>())
    return analyzeReplicaAffineIndex(conversion.getInput(), depth + 1);
  if (auto rename = value.getDefiningOp<riscv::ReshapeOp>()) {
    auto input = rename.getInput().getType();
    auto output = rename.getResult().getType();
    if (input.getShape() != output.getShape() ||
        !llvm::equal(rename.getOrder(), input.getAxisIds().asArrayRef()))
      return std::nullopt;
    auto relation = analyzeReplicaAffineIndex(rename.getInput(), depth + 1);
    if (!relation) return std::nullopt;
    llvm::DenseMap<int64_t, int64_t> renamed;
    for (auto [sourceAxis, resultAxis] : llvm::zip(
             input.getAxisIds().asArrayRef(), output.getAxisIds().asArrayRef()))
      if (auto found = relation->axisCoefficients.find(sourceAxis);
          found != relation->axisCoefficients.end())
        renamed[resultAxis] = found->second;
    relation->axisCoefficients = std::move(renamed);
    return relation;
  }
  if (auto cast = value.getDefiningOp<riscv::CastOp>())
    return analyzeReplicaAffineIndex(cast.getInput(), depth + 1);
  if (auto widen = value.getDefiningOp<riscv::WidenOp>())
    return analyzeReplicaAffineIndex(widen.getInput(), depth + 1);
  if (auto broadcast = value.getDefiningOp<riscv::RVVAxisBroadcastOp>())
    return analyzeReplicaAffineIndex(broadcast.getInput(), depth + 1);
  if (auto constant = constantInteger(value)) {
    ReplicaAffineIndex result;
    result.constant = *constant;
    return result;
  }
  if (auto iota = value.getDefiningOp<riscv::IotaOp>()) {
    auto type = mlir::dyn_cast<riscv::ValueType>(iota.getResult().getType());
    if (!type || type.getAxisIds().size() != 1 ||
        iota.getStart() >
            static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
      return std::nullopt;
    ReplicaAffineIndex result;
    result.constant = static_cast<int64_t>(iota.getStart());
    result.axisCoefficients[type.getAxisIds()[0]] = 1;
    return result;
  }
  if (auto binary = value.getDefiningOp<riscv::BinaryOp>()) {
    if (binary.getKind() == "add" || binary.getKind() == "sub") {
      auto lhs = analyzeReplicaAffineIndex(binary.getLhs(), depth + 1);
      auto rhs = analyzeReplicaAffineIndex(binary.getRhs(), depth + 1);
      if (!lhs || !rhs ||
          !combineReplicaAffine(*lhs, *rhs, binary.getKind() == "sub"))
        return std::nullopt;
      return lhs;
    }
    if (binary.getKind() == "mul") {
      mlir::Value source;
      std::optional<int64_t> factor;
      if ((factor = constantInteger(binary.getRhs())))
        source = binary.getLhs();
      else if ((factor = constantInteger(binary.getLhs())))
        source = binary.getRhs();
      if (!source || !factor || *factor <= 0)
        return std::nullopt;
      auto result = analyzeReplicaAffineIndex(source, depth + 1);
      if (!result || !checkedScale(result->constant, *factor,
                                   result->constant))
        return std::nullopt;
      for (auto &[axis, coefficient] : result->axisCoefficients)
        if (!checkedScale(coefficient, *factor, coefficient))
          return std::nullopt;
      if (result->dynamicMultiple &&
          !checkedScale(result->dynamicMultiple, *factor,
                        result->dynamicMultiple))
        return std::nullopt;
      return result;
    }
    return std::nullopt;
  }
  if (!isSingleScalarCoordinate(value))
    return std::nullopt;
  ReplicaAffineIndex result;
  result.dynamicMultiple = 1;
  return result;
}

llvm::SmallVector<std::pair<int64_t, int64_t>>
replicaAxes(riscv::ValueType value) {
  llvm::SmallVector<std::pair<int64_t, int64_t>> result;
  for (auto [axis, factor] :
       llvm::zip(value.getAxisIds().asArrayRef(),
                 value.getLayout().getReplicaFactors().asArrayRef()))
    if (factor > 1)
      result.emplace_back(axis, factor);
  return result;
}

std::optional<llvm::DenseMap<int64_t, int64_t>>
replicaCoordinates(riscv::ValueType value, int64_t part) {
  auto axes = replicaAxes(value);
  llvm::DenseMap<int64_t, int64_t> result;
  int64_t remaining = part;
  for (int64_t position = static_cast<int64_t>(axes.size()) - 1;
       position >= 0; --position) {
    const auto &[axis, extent] = axes[static_cast<size_t>(position)];
    if (extent <= 0)
      return std::nullopt;
    result[axis] = remaining % extent;
    remaining /= extent;
  }
  if (remaining)
    return std::nullopt;
  return result;
}

std::optional<int64_t>
replicaPartFor(riscv::ValueType value,
               const llvm::DenseMap<int64_t, int64_t> &coordinates) {
  int64_t part = 0;
  for (auto [axis, factor] :
       llvm::zip(value.getAxisIds().asArrayRef(),
                 value.getLayout().getReplicaFactors().asArrayRef())) {
    if (factor <= 0 || part > std::numeric_limits<int64_t>::max() / factor)
      return std::nullopt;
    int64_t coordinate = 0;
    if (factor > 1) {
      auto found = coordinates.find(axis);
      if (found == coordinates.end() || found->second < 0 ||
          found->second >= factor)
        return std::nullopt;
      coordinate = found->second;
    }
    part = part * factor + coordinate;
  }
  return part;
}

std::optional<VectorReplicaGatherPlan>
planVectorReplicaGather(riscv::ExtractOp operation, mlir::Value index) {
  auto input = operation.getInput().getType();
  auto result = mlir::dyn_cast<riscv::ValueType>(operation.getResult().getType());
  auto indexType = mlir::dyn_cast<riscv::ValueType>(index.getType());
  if (!result || !indexType || input.getLayout().getCarrier() != "rvv" ||
      result.getLayout().getCarrier() != "scalar" ||
      indexType.getLayout().getCarrier() != "scalar")
    return std::nullopt;

  size_t gatherDimension = operation.getSelectors().size();
  size_t indexCursor = 0;
  unsigned gatherCount = 0;
  for (auto [dimension, selectorAttribute] :
       llvm::enumerate(operation.getSelectors())) {
    llvm::StringRef selector =
        mlir::cast<mlir::StringAttr>(selectorAttribute).getValue();
    if (selector == "all")
      continue;
    if (indexCursor >= operation.getIndices().size())
      return std::nullopt;
    if (selector == "gather") {
      ++gatherCount;
      gatherDimension = dimension;
      if (operation.getIndices()[indexCursor] != index)
        return std::nullopt;
    } else {
      // The selected lane-to-replica ABI carries one gather only. A fixed
      // projection of another dimension needs the general extract lowering.
      return std::nullopt;
    }
    ++indexCursor;
  }
  if (gatherCount != 1 || indexCursor != operation.getIndices().size() ||
      gatherDimension >= input.getAxisIds().size())
    return std::nullopt;

  auto sourceTime = riscv_internal::staticProduct(
      input.getLayout().getTimeFactors().asArrayRef());
  auto sourceLanes = riscv_internal::staticProduct(
      input.getLayout().getLaneFactors().asArrayRef());
  auto sourceParts = riscv_internal::staticProduct(
      input.getLayout().getReplicaFactors().asArrayRef());
  auto resultTime = riscv_internal::staticProduct(
      result.getLayout().getTimeFactors().asArrayRef());
  auto resultLanes = riscv_internal::staticProduct(
      result.getLayout().getLaneFactors().asArrayRef());
  auto resultParts = riscv_internal::staticProduct(
      result.getLayout().getReplicaFactors().asArrayRef());
  auto indexTime = riscv_internal::staticProduct(
      indexType.getLayout().getTimeFactors().asArrayRef());
  auto indexLanes = riscv_internal::staticProduct(
      indexType.getLayout().getLaneFactors().asArrayRef());
  auto indexParts = riscv_internal::staticProduct(
      indexType.getLayout().getReplicaFactors().asArrayRef());
  if (!sourceTime || *sourceTime != 1 || !sourceLanes || *sourceLanes <= 1 ||
      !sourceParts || *sourceParts <= 0 || !resultTime || *resultTime != 1 ||
      !resultLanes || *resultLanes != 1 || !resultParts || *resultParts <= 0 ||
      !indexTime || *indexTime != 1 || !indexLanes || *indexLanes != 1 ||
      !indexParts || *indexParts <= 0)
    return std::nullopt;

  for (size_t dimension = 0; dimension < input.getAxisIds().size(); ++dimension) {
    const int64_t laneFactor = input.getLayout().getLaneFactors()[dimension];
    if (dimension == gatherDimension) {
      if (laneFactor != *sourceLanes || input.getShape()[dimension] != laneFactor)
        return std::nullopt;
    } else if (laneFactor != 1) {
      return std::nullopt;
    }
  }

  auto matchingResultReplica = [&](int64_t axis,
                                   int64_t factor) -> bool {
    auto found = llvm::find(result.getAxisIds().asArrayRef(), axis);
    if (found == result.getAxisIds().asArrayRef().end())
      return factor == 1;
    const size_t position = static_cast<size_t>(
        found - result.getAxisIds().asArrayRef().begin());
    return result.getLayout().getReplicaFactors()[position] == factor;
  };
  for (auto [axis, factor] :
       llvm::zip(indexType.getAxisIds().asArrayRef(),
                 indexType.getLayout().getReplicaFactors().asArrayRef()))
    if (!matchingResultReplica(axis, factor))
      return std::nullopt;
  for (auto [axis, factor] :
       llvm::zip(input.getAxisIds().asArrayRef(),
                 input.getLayout().getReplicaFactors().asArrayRef()))
    if (axis != input.getAxisIds()[gatherDimension] &&
        !matchingResultReplica(axis, factor))
      return std::nullopt;

  VectorReplicaGatherPlan plan;
  plan.laneCount = *sourceLanes;
  plan.sourceParts.reserve(*resultParts);
  plan.indexParts.reserve(*resultParts);
  for (int64_t part = 0; part < *resultParts; ++part) {
    auto coordinates = replicaCoordinates(result, part);
    if (!coordinates)
      return std::nullopt;
    auto sourcePart = replicaPartFor(input, *coordinates);
    auto indexPart = replicaPartFor(indexType, *coordinates);
    if (!sourcePart || !indexPart || *sourcePart < 0 ||
        *sourcePart >= *sourceParts || *indexPart < 0 ||
        *indexPart >= *indexParts)
      return std::nullopt;
    plan.sourceParts.push_back(*sourcePart);
    plan.indexParts.push_back(*indexPart);
  }
  return plan;
}

std::optional<ScalarReplicaGatherPlan>
planScalarReplicaGather(riscv::ExtractOp operation, mlir::Value index) {
  auto reject = [&](llvm::StringRef reason)
      -> std::optional<ScalarReplicaGatherPlan> {
    (void)reason;
    return std::nullopt;
  };
  auto input = operation.getInput().getType();
  auto result = mlir::dyn_cast<riscv::ValueType>(operation.getResult().getType());
  auto indexType = mlir::dyn_cast<riscv::ValueType>(index.getType());
  if (!result || !indexType || input.getLayout().getCarrier() != "scalar" ||
      result.getLayout().getCarrier() != "scalar" ||
      indexType.getLayout().getCarrier() != "scalar")
    return reject("carrier");
  auto inputTime = riscv_internal::staticProduct(
      input.getLayout().getTimeFactors().asArrayRef());
  auto resultTime = riscv_internal::staticProduct(
      result.getLayout().getTimeFactors().asArrayRef());
  auto indexTime = riscv_internal::staticProduct(
      indexType.getLayout().getTimeFactors().asArrayRef());
  auto inputParts = riscv_internal::staticProduct(
      input.getLayout().getReplicaFactors().asArrayRef());
  auto resultParts = riscv_internal::staticProduct(
      result.getLayout().getReplicaFactors().asArrayRef());
  auto indexParts = riscv_internal::staticProduct(
      indexType.getLayout().getReplicaFactors().asArrayRef());
  if (!inputTime || *inputTime != 1 || !resultTime || *resultTime != 1 ||
      !indexTime || *indexTime != 1 || !inputParts || !resultParts ||
      !indexParts || *resultParts <= 1 || *indexParts <= 1)
    return reject("part counts");

  size_t gatherDimension = operation.getSelectors().size();
  size_t indexCursor = 0;
  unsigned gatherCount = 0;
  for (auto [dimension, selectorAttribute] :
       llvm::enumerate(operation.getSelectors())) {
    llvm::StringRef selector =
        mlir::cast<mlir::StringAttr>(selectorAttribute).getValue();
    if (selector == "all")
      continue;
    if (indexCursor >= operation.getIndices().size())
      return reject("selector index");
    if (selector == "gather") {
      ++gatherCount;
      gatherDimension = dimension;
      if (operation.getIndices()[indexCursor] != index)
        return reject("gather index identity");
    }
    ++indexCursor;
  }
  if (gatherCount != 1 || indexCursor != operation.getIndices().size() ||
      gatherDimension >= input.getAxisIds().size())
    return reject("gather selector");

  auto resultAxes = replicaAxes(result);
  auto indexAxes = replicaAxes(indexType);
  auto factorFor = [](llvm::ArrayRef<std::pair<int64_t, int64_t>> axes,
                      int64_t axis) -> std::optional<int64_t> {
    auto found = llvm::find_if(
        axes, [&](const auto &entry) { return entry.first == axis; });
    return found == axes.end() ? std::nullopt
                               : std::optional<int64_t>(found->second);
  };
  for (const auto &[axis, factor] : indexAxes)
    if (factorFor(resultAxes, axis) != factor)
      return reject("index/result replica axes");
  const int64_t gatherAxis = input.getAxisIds()[gatherDimension];
  const int64_t gatherFactor =
      input.getLayout().getReplicaFactors()[gatherDimension];
  if (gatherFactor <= 1 || gatherFactor % *indexParts)
    return reject("gather source factor");
  auto inputAxes = replicaAxes(input);
  for (const auto &[axis, factor] : inputAxes)
    if (axis != gatherAxis && factorFor(resultAxes, axis) != factor)
      return reject("retained source axes");
  auto affine = analyzeReplicaAffineIndex(index);
  if (!affine ||
      (affine->dynamicMultiple &&
       affine->dynamicMultiple % *indexParts))
    return reject("affine dynamic base");
  llvm::DenseSet<int64_t> replicaAxisSet;
  for (const auto &[axis, factor] : indexAxes)
    replicaAxisSet.insert(axis);
  for (const auto &[axis, coefficient] : affine->axisCoefficients)
    if (!replicaAxisSet.contains(axis))
      return reject("affine axis ownership");

  auto evaluateIndex = [&](const llvm::DenseMap<int64_t, int64_t> &coordinates)
      -> std::optional<int64_t> {
    int64_t relative = affine->constant;
    for (const auto &[axis, coefficient] : affine->axisCoefficients) {
      int64_t term = 0;
      if (!checkedScale(coordinates.lookup(axis), coefficient, term) ||
          !checkedAdd(relative, term, relative))
        return std::nullopt;
    }
    return relative;
  };
  auto evaluateResidue = [&](const llvm::DenseMap<int64_t, int64_t> &coordinates)
      -> std::optional<int64_t> {
    auto relative = evaluateIndex(coordinates);
    if (!relative)
      return std::nullopt;
    int64_t residue = *relative % *indexParts;
    if (residue < 0)
      residue += *indexParts;
    return residue;
  };

  llvm::DenseSet<int64_t> seen;
  for (int64_t part = 0; part < *indexParts; ++part) {
    auto coordinates = replicaCoordinates(indexType, part);
    if (!coordinates)
      return reject("replica coordinate");
    auto selected = affine->dynamicMultiple ? evaluateResidue(*coordinates)
                                            : evaluateIndex(*coordinates);
    if (!selected || (!affine->dynamicMultiple &&
                      (*selected < 0 || *selected >= gatherFactor)))
      return reject("affine evaluation");
    if (!seen.insert(*selected).second)
      return reject("residue permutation");
  }
  if (seen.size() != static_cast<size_t>(*indexParts))
    return reject("residue coverage");

  ScalarReplicaGatherPlan plan;
  plan.arity = affine->dynamicMultiple ? gatherFactor / *indexParts : 1;
  plan.candidates.reserve(*resultParts * plan.arity);
  plan.keys.reserve(*resultParts * plan.arity);
  plan.localBases.reserve(*resultParts);
  for (int64_t part = 0; part < *resultParts; ++part) {
    auto coordinates = replicaCoordinates(result, part);
    if (!coordinates)
      return reject("result replica coordinate");
    auto selected = affine->dynamicMultiple ? evaluateResidue(*coordinates)
                                            : evaluateIndex(*coordinates);
    if (!selected)
      return reject("result affine evaluation");
    std::optional<int64_t> localBase;
    for (int64_t cohort = 0; cohort < plan.arity; ++cohort) {
      const int64_t key =
          *selected + (affine->dynamicMultiple ? cohort * *indexParts : 0);
      int64_t sourcePart = 0;
      for (auto [axis, factor] :
           llvm::zip(input.getAxisIds().asArrayRef(),
                     input.getLayout().getReplicaFactors().asArrayRef())) {
        int64_t coordinate =
            axis == gatherAxis ? key : coordinates->lookup(axis);
        if (factor <= 0 || coordinate < 0 || coordinate >= factor)
          return reject("source replica coordinate");
        sourcePart = sourcePart * factor + coordinate;
      }
      if (sourcePart < 0 || sourcePart >= *inputParts)
        return reject("source replica part");
      const int64_t candidateBase = sourcePart - key;
      if (localBase && *localBase != candidateBase)
        return reject("local gather base");
      localBase = candidateBase;
      plan.candidates.push_back(sourcePart);
      plan.keys.push_back(key);
    }
    if (!localBase)
      return reject("local gather base missing");
    plan.localBases.push_back(*localBase);
  }
  return plan;
}

void eraseDeadRegularIndexChain(mlir::Value value,
                                llvm::DenseSet<mlir::Operation *> &visited,
                                mlir::IRRewriter &rewriter) {
  mlir::Operation *definition = value.getDefiningOp();
  const bool hasUses =
      definition && llvm::any_of(definition->getResults(), [](mlir::Value result) {
        return !result.use_empty();
      });
  if (!definition || !visited.insert(definition).second || hasUses ||
      !mlir::isa<riscv::IotaOp, riscv::BinaryOp, riscv::ConvertLayoutOp>(
          definition))
    return;
  llvm::SmallVector<mlir::Value> operands(definition->getOperands());
  rewriter.eraseOp(definition);
  for (mlir::Value operand : operands)
    eraseDeadRegularIndexChain(operand, visited, rewriter);
}

riscv::AccessAttr makeAccess(mlir::Builder &builder, llvm::StringRef form,
                             llvm::StringRef mapping, int64_t alignment,
                             int64_t group = 0, int64_t layer = 0,
                             int64_t joinFields = 0, int64_t joinLowBits = 0,
                             int64_t joinRole = 0,
                             int64_t bitOffset = 0, int64_t storageBits = 0,
                             llvm::StringRef order = "none",
                             int64_t chunkBytes = 1) {
  return riscv::AccessAttr::get(
      builder.getContext(), form, mapping, std::max<int64_t>(1, alignment),
      form == "indexed" ? 32 : 0, form == "segment" ? 2 : 0, group,
      layer, joinFields, joinLowBits, joinRole, bitOffset, storageBits, order,
      chunkBytes);
}

riscv::LeafAttr transferLeaf(mlir::Builder &builder, llvm::StringRef family,
                             llvm::StringRef instruction) {
  return riscv_internal::leaf(builder, "transfer", family, instruction,
                              instruction, 0, 0);
}

struct IndexedEntryPhysicalChoice {
  riscv::AccessAttr access;
  riscv::LeafAttr leaf;
};

IndexedEntryPhysicalChoice
selectIndexedEntryPhysicalChoice(mlir::Builder &builder,
                                 riscv::ValueType result,
                                 bool vectorEntries,
                                 mlir::Value source,
                                 mlir::Value byteOffsets,
                                 int64_t entryByteStride) {
  const int64_t entryAlignment =
      riscv_internal::indexedEntryAlignment(source, byteOffsets, entryByteStride);
  const unsigned payloadBits =
      riscv_internal::logicalBitWidth(result.getElementType());
  const int64_t payloadBytes =
      payloadBits && payloadBits % 8 == 0
          ? static_cast<int64_t>(payloadBits / 8)
          : 0;
  const bool byteLoad =
      !vectorEntries && payloadBytes > 1 && entryAlignment < payloadBytes;
  const llvm::StringRef family =
      vectorEntries ? "indexed-entry-gather" : "indexed-entry-load";
  const llvm::StringRef instruction =
      vectorEntries ? "rvv.indexed-entry-gather"
                    : byteLoad ? "rvv.indexed-entry-byte-load"
                               : "rvv.indexed-entry-load";
  return {
      makeAccess(builder, vectorEntries ? "indexed" : "unit", "natural",
                 vectorEntries ? 1 : entryAlignment),
      riscv_internal::leaf(builder, "rvv", family, instruction, instruction,
                           0, 0)};
}

mlir::LogicalResult verifyAccessCapability(mlir::Operation *operation,
                                           riscv::AccessAttr access) {
  auto kernel = operation->getParentOfType<riscv::KernelOp>();
  if (!kernel)
    return operation->emitError("physical memory edge is outside a RISC-V kernel");
  auto target = kernel.getTarget();
  if (access.getForm() == "indexed" && !target.getHasIndexedMemory())
    return operation->emitError(
        "selected indexed memory form is unsupported by the target profile");
  if (access.getForm() == "segment" && !target.getHasSegmentMemory())
    return operation->emitError(
        "selected segment memory form is unsupported by the target profile");
  return mlir::success();
}

bool laneTraversesRecords(riscv::FieldOp operation, mlir::Type physicalType) {
  auto field = mlir::dyn_cast<riscv::ValueType>(operation.getResult().getType());
  auto physical = mlir::dyn_cast<riscv::ValueType>(physicalType);
  riscv_internal::FieldFacts facts = riscv_internal::fieldFacts(operation);
  if (!field || !physical || physical.getLayout().getCarrier() != "rvv" ||
      facts.logicalRank < 0 ||
      facts.logicalRank > static_cast<int64_t>(field.getShape().size()))
    return false;
  int64_t laneAxis = 0;
  for (auto [axis, factor] :
       llvm::zip(physical.getAxisIds().asArrayRef(),
                 physical.getLayout().getLaneFactors().asArrayRef()))
    if (factor > 1) {
      if (laneAxis)
        return false;
      laneAxis = axis;
    }
  if (!laneAxis)
    return false;
  const int64_t outerRank =
      static_cast<int64_t>(field.getShape().size()) - facts.logicalRank;
  return llvm::is_contained(
      field.getAxisIds().asArrayRef().take_front(outerRank), laneAxis);
}

bool isNaturalByteIdentity(const riscv_internal::FieldFacts &facts,
                           mlir::Type elementType) {
  return facts.mapping == "grouped_layered" && facts.group > 0 &&
         facts.group == facts.layer &&
         riscv_internal::logicalBitWidth(elementType) == 8;
}

riscv::AccessAttr fieldAccess(mlir::Builder &builder,
                              riscv::FieldOp operation,
                              mlir::Type physicalType) {
  riscv_internal::FieldFacts facts = riscv_internal::fieldFacts(operation);
  llvm::StringRef mapping = facts.mapping;
  // A byte-sized grouped field with one layer per group has the same affine
  // byte map as natural storage: floor(i / group) * group + i % group == i.
  // Record that identity in the selected physical edge so later memory ops do
  // not have to reinterpret a nominal grouped mapping as a byte base.
  auto result = mlir::dyn_cast<riscv::ValueType>(operation.getResult().getType());
  if (result && isNaturalByteIdentity(facts, result.getElementType()))
    mapping = "natural";
  llvm::StringRef form = mapping == "natural" ? "unit" : "indexed";
  if ((mapping == "natural" && facts.scalarPerRecord) ||
      laneTraversesRecords(operation, physicalType))
    form = "strided";
  auto readType = mlir::dyn_cast<riscv::ValueType>(physicalType);
  auto ownerEncoding = mlir::dyn_cast<kernel::EncodingType>(
      riscv_internal::logicalElement(operation.getOwner().getType()));
  if (readType && ownerEncoding && mapping == "natural" &&
      facts.logicalRank == 1 && facts.chunkBytes == 1 &&
      riscv_internal::logicalBitWidth(readType.getElementType()) == 8 &&
      riscv_internal::interleaveRows(operation, ownerEncoding) > 1) {
    auto lanes = readType.getLayout().getLaneFactors().asArrayRef();
    if (!lanes.empty() && lanes.back() > 1 &&
        llvm::all_of(lanes.drop_back(), [](int64_t factor) { return factor == 1; }))
      form = "strided";
  }
  auto access = makeAccess(builder, form, mapping, facts.alignment, facts.group,
                    facts.layer, facts.joinFields, facts.joinLowBits,
                    facts.joinRole, facts.bitOffset, facts.storageBits,
                    facts.order, facts.chunkBytes);
  if (riscv::isContiguousInterleavedScalarRead(operation.getResult(), readType, access))
    return makeAccess(builder, "unit", mapping, facts.alignment, facts.group,
        facts.layer, facts.joinFields, facts.joinLowBits, facts.joinRole,
        facts.bitOffset, facts.storageBits, facts.order, facts.chunkBytes);
  return access;
}

bool collectEncodedScalarRoots(
    mlir::Value value, mlir::Block *block,
    llvm::DenseSet<mlir::Operation *> &visited,
    llvm::SmallVectorImpl<riscv::ExtractOp> &roots) {
  mlir::Operation *definition = value.getDefiningOp();
  if (!definition)
    return true;
  if (definition->getBlock() != block)
    return false;
  if (!visited.insert(definition).second)
    return true;
  if (auto extract = mlir::dyn_cast<riscv::ExtractOp>(definition)) {
    auto field = riscv_internal::sourceField(extract.getInput());
    if (!field || extract.getAccess().getMapping() != "natural" ||
        extract.getAccess().getBitOffset() % 8)
      return false;
    roots.push_back(extract);
    return true;
  }
  if (mlir::isa<riscv::ConstantOp, riscv::IotaOp>(definition))
    return true;
  if (definition->getNumResults() != 1 ||
      !mlir::isMemoryEffectFree(definition) ||
      mlir::isa<riscv::RegisterMaterializeOp>(definition) ||
      !mlir::isa<riscv::UnaryOp, riscv::BinaryOp, riscv::CastOp,
                 riscv::NarrowOp, riscv::WidenOp,
                 riscv::ConvertLayoutOp>(definition))
    return false;
  for (mlir::Value operand : definition->getOperands()) {
    auto type = mlir::dyn_cast<riscv::ValueType>(operand.getType());
    if (type && type.getLayout().getCarrier() != "scalar")
      return false;
    if (!collectEncodedScalarRoots(operand, block, visited, roots))
      return false;
  }
  return true;
}

bool needsScalarEncodedShare(mlir::Value value) {
  auto result = mlir::dyn_cast<riscv::ValueType>(value.getType());
  const bool scalar =
      value.getType().isIndex() ||
      mlir::isa<mlir::IntegerType, mlir::FloatType>(value.getType()) ||
      (result && result.getLayout().getCarrier() == "scalar");
  llvm::DenseSet<mlir::Operation *> visited;
  llvm::SmallVector<riscv::ExtractOp> roots;
  if (!scalar ||
      !collectEncodedScalarRoots(value, value.getParentBlock(), visited, roots) ||
      roots.empty())
    return false;
  auto rootField = riscv_internal::sourceField(roots.front().getInput());
  if (!rootField)
    return false;
  for (riscv::ExtractOp root : llvm::drop_begin(roots)) {
    auto field = riscv_internal::sourceField(root.getInput());
    if (!field || field.getOwner() != rootField.getOwner() ||
        field.getName() != rootField.getName())
      return false;
  }

  auto element = mlir::dyn_cast<mlir::IntegerType>(
      riscv_internal::logicalElement(value.getType()));
  if (!element || (element.getWidth() != 8 && element.getWidth() != 16 &&
                   element.getWidth() != 32))
    return false;

  unsigned uses = 0;
  for (mlir::OpOperand &use : value.getUses()) {
    if (use.getOwner()->getBlock() != value.getParentBlock() ||
        mlir::isa<riscv::RegisterMaterializeOp>(use.getOwner()))
      return false;
    ++uses;
  }
  return uses > 1;
}

struct CrossLevelEncodedSupply {
  mlir::scf::ForOp loop;
  riscv::FieldOp innerField;
  riscv::ExtractOp extract;
  riscv::BinaryOp decode;
  riscv::PhysicalPointOp point;
  riscv::PhysicalPointOp parent;
  riscv::FieldOp outerField;
  mlir::Value localIndex;
  mlir::Value mask;
  int64_t maskValue = 0;
  int64_t partition = 0;
};

bool isOnlySelector(riscv::ExtractOp extract, llvm::StringRef expected) {
  return extract.getSelectors().size() == 1 &&
         mlir::cast<mlir::StringAttr>(extract.getSelectors()[0])
                 .getValue() == expected &&
         extract.getIndices().size() == 1;
}

std::optional<mlir::Value>
subLevelOrdinal(riscv::PhysicalPointOp point,
                riscv::PhysicalPointOp parent, int64_t partition) {
  auto addition = point.getBase().getDefiningOp<mlir::arith::AddIOp>();
  if (!addition || partition <= 0)
    return std::nullopt;
  mlir::Value offset;
  if (addition.getLhs() == parent.getBase())
    offset = addition.getRhs();
  else if (addition.getRhs() == parent.getBase())
    offset = addition.getLhs();
  else
    return std::nullopt;
  auto multiply = offset.getDefiningOp<mlir::arith::MulIOp>();
  if (!multiply)
    return std::nullopt;
  auto lhs = constantInteger(multiply.getLhs());
  auto rhs = constantInteger(multiply.getRhs());
  if (lhs && *lhs == partition)
    return multiply.getRhs();
  if (rhs && *rhs == partition)
    return multiply.getLhs();
  return std::nullopt;
}

std::optional<mlir::Value>
materializeDomainBitmaskByteBase(riscv::FieldOp field,
                                 riscv::PhysicalPointOp point,
                                 const riscv_internal::FieldFacts &facts,
                                 mlir::Operation *origin,
                                 mlir::IRRewriter &rewriter) {
  mlir::Value owner = field.getOwner();
  while (true) {
    if (auto stage = owner.getDefiningOp<riscv::MaterializeOp>()) owner = stage.getInput();
    else if (auto stage = owner.getDefiningOp<riscv::RegisterMaterializeOp>()) owner = stage.getInput();
    else break;
  }
  auto load = owner.getDefiningOp<riscv::LoadOp>();
  auto slice = load ? load.getRegion().getDefiningOp<riscv::SliceOp>()
                    : riscv::SliceOp();
  riscv::PhysicalPointOp recordPoint;
  if (slice)
    for (mlir::Value index : slice.getIndices())
      if (auto candidate = index.getDefiningOp<riscv::PhysicalPointOp>();
          candidate && candidate.getResult().getType().getDomain().getAxisId() ==
                           point.getResult().getType().getDomain().getAxisId()) {
        recordPoint = candidate;
        break;
      }
  if (!recordPoint || facts.group <= 0 || facts.layer <= 0)
    return std::nullopt;

  riscv::PhysicalPointOp cursor = point;
  while (cursor && cursor != recordPoint) {
    auto partition = constantInteger(cursor.getPartition());
    if (!partition || *partition <= 0 || *partition % facts.group)
      return std::nullopt;
    cursor = cursor.getParent().getDefiningOp<riscv::PhysicalPointOp>();
  }
  if (cursor != recordPoint)
    return std::nullopt;

  auto relative = riscv::BinaryOp::create(rewriter,
      origin->getLoc(), rewriter.getIndexType(), point.getBase(),
      recordPoint.getBase(), "sub", riscv_internal::unselectedLeaf(rewriter));
  riscv_internal::copyOrigin(origin, relative);
  mlir::Value byteBase = relative.getResult();
  if (facts.group != 1) {
    auto group = riscv::ConstantOp::create(rewriter,
        origin->getLoc(), rewriter.getIndexType(),
        rewriter.getIndexAttr(facts.group));
    auto divided = riscv::BinaryOp::create(rewriter,
        origin->getLoc(), rewriter.getIndexType(), byteBase,
        group.getResult(), "div", riscv_internal::unselectedLeaf(rewriter));
    riscv_internal::copyOrigin(origin, group);
    riscv_internal::copyOrigin(origin, divided);
    byteBase = divided.getResult();
  }
  if (facts.layer == 1)
    return byteBase;
  auto layer = riscv::ConstantOp::create(rewriter,
      origin->getLoc(), rewriter.getIndexType(),
      rewriter.getIndexAttr(facts.layer));
  auto multiplied = riscv::BinaryOp::create(rewriter,
      origin->getLoc(), rewriter.getIndexType(), byteBase, layer.getResult(),
      "mul", riscv_internal::unselectedLeaf(rewriter));
  riscv_internal::copyOrigin(origin, layer);
  riscv_internal::copyOrigin(origin, multiplied);
  return multiplied.getResult();
}

riscv::FieldOp outerRVVFieldFor(riscv::FieldOp inner,
                                mlir::scf::ForOp loop) {
  auto innerType = mlir::dyn_cast<riscv::ValueType>(inner.getResult().getType());
  if (!innerType || innerType.getLayout().getCarrier() != "local")
    return {};
  riscv::FieldOp selected;
  for (mlir::Operation &operation : *loop->getBlock()) {
    auto candidate = mlir::dyn_cast<riscv::FieldOp>(operation);
    auto type = candidate
                    ? mlir::dyn_cast<riscv::ValueType>(
                          candidate.getResult().getType())
                    : riscv::ValueType();
    if (!candidate || candidate.getOwner() != inner.getOwner() ||
        candidate.getName() != inner.getName() || !type ||
        type.getLayout().getCarrier() != "rvv" ||
        type.getElementType() != innerType.getElementType() ||
        type.getShape() != innerType.getShape() ||
        type.getAxisIds() != innerType.getAxisIds())
      continue;
    const bool hasOuterUse = llvm::any_of(
        candidate.getResult().getUsers(),
        [&](mlir::Operation *user) { return !loop->isAncestor(user); });
    if (!hasOuterUse)
      continue;
    if (selected)
      return {};
    selected = candidate;
  }
  return selected;
}

std::optional<CrossLevelEncodedSupply>
matchCrossLevelEncodedSupply(riscv::ExtractOp extract) {
  CrossLevelEncodedSupply result;
  result.extract = extract;
  result.loop = extract->getParentOfType<mlir::scf::ForOp>();
  result.innerField = extract.getInput().getDefiningOp<riscv::FieldOp>();
  result.point = extract.getIndices().empty()
                     ? riscv::PhysicalPointOp()
                     : extract.getIndices().front().getDefiningOp<
                           riscv::PhysicalPointOp>();
  result.parent = result.point
                      ? result.point.getParent().getDefiningOp<
                            riscv::PhysicalPointOp>()
                      : riscv::PhysicalPointOp();
  auto partition = result.point
                       ? result.point.getPartition()
                             .getDefiningOp<mlir::arith::ConstantIndexOp>()
                       : mlir::arith::ConstantIndexOp();
  if (!result.loop || !result.innerField || !result.point || !result.parent ||
      !partition || !isOnlySelector(extract, "group_index") ||
      extract.getResult().getUses().empty() ||
      !extract.getResult().hasOneUse())
    return std::nullopt;
  result.partition = partition.value();
  auto ordinal = subLevelOrdinal(result.point, result.parent, result.partition);
  if (!ordinal)
    return std::nullopt;
  result.localIndex = *ordinal;

  result.decode = mlir::dyn_cast<riscv::BinaryOp>(
      extract.getResult().use_begin()->getOwner());
  if (!result.decode || result.decode.getKind() != "and" ||
      !result.decode.getResult().hasOneUse())
    return std::nullopt;
  if (result.decode.getLhs() == extract.getResult())
    result.mask = result.decode.getRhs();
  else if (result.decode.getRhs() == extract.getResult())
    result.mask = result.decode.getLhs();
  else
    return std::nullopt;
  auto mask = constantInteger(result.mask);
  if (!mask || *mask <= 0)
    return std::nullopt;
  result.maskValue = *mask;
  result.outerField = outerRVVFieldFor(result.innerField, result.loop);
  if (!result.outerField)
    return std::nullopt;
  return result;
}

bool sameCrossLevelSupply(const CrossLevelEncodedSupply &lhs,
                          const CrossLevelEncodedSupply &rhs) {
  return lhs.loop == rhs.loop && lhs.outerField == rhs.outerField &&
         lhs.parent == rhs.parent && lhs.maskValue == rhs.maskValue &&
         lhs.partition == rhs.partition;
}

std::optional<riscv::ValueType>
localValueForRVVSupply(mlir::Builder &builder, riscv::ValueType input) {
  auto layout = input.getLayout();
  if (layout.getCarrier() != "rvv" || input.getShape().empty())
    return std::nullopt;
  llvm::SmallVector<int64_t> ones(input.getShape().size(), 1);
  llvm::SmallVector<int64_t> local;
  local.reserve(input.getShape().size());
  int64_t laneDimensions = 0;
  for (size_t dimension = 0; dimension < input.getShape().size(); ++dimension) {
    const int64_t lane = layout.getLaneFactors()[dimension];
    const int64_t replica = layout.getReplicaFactors()[dimension];
    if (layout.getTimeFactors()[dimension] != 1 ||
        layout.getFragmentFactors()[dimension] != 1 ||
        layout.getLocalFactors()[dimension] != 1 || lane <= 0 || replica <= 0)
      return std::nullopt;
    if (lane > 1) {
      ++laneDimensions;
      if (dimension + 1 != input.getShape().size() || replica != 1)
        return std::nullopt;
      local.push_back(lane);
    } else {
      local.push_back(replica);
    }
    if (input.getShape()[dimension] != lane * replica)
      return std::nullopt;
  }
  if (laneDimensions != 1)
    return std::nullopt;
  auto localLayout = riscv::LayoutAttr::get(
      builder.getContext(), "local", input.getAxisIds(),
      riscv_internal::integers(builder, ones),
      riscv_internal::integers(builder, ones),
      riscv_internal::integers(builder, ones),
      riscv_internal::integers(builder, ones),
      riscv_internal::integers(builder, local), layout.getSew(), 0, 1, 0,
      "full");
  return riscv::ValueType::get(builder.getContext(), input.getElementType(),
                              input.getShape(), input.getAxisIds(), localLayout);
}

void materializeCrossLevelEncodedSupplies(mlir::ModuleOp module,
                                          mlir::IRRewriter &rewriter) {
  llvm::SmallVector<CrossLevelEncodedSupply> candidates;
  module.walk([&](riscv::ExtractOp extract) {
    if (auto candidate = matchCrossLevelEncodedSupply(extract))
      candidates.push_back(*candidate);
  });
  llvm::DenseSet<mlir::Operation *> consumed;
  int64_t nextAlias = 0;
  int64_t nextBirth = 0;
  module.walk([&](riscv::LocalAllocOp allocation) {
    auto type = allocation.getResult().getType();
    nextAlias = std::max(nextAlias, type.getAliasSet() + 1);
    nextBirth = std::max(nextBirth, type.getBirthId() + 1);
  });

  for (CrossLevelEncodedSupply &leader : candidates) {
    if (consumed.contains(leader.extract))
      continue;
    llvm::SmallVector<CrossLevelEncodedSupply *> group;
    for (CrossLevelEncodedSupply &candidate : candidates)
      if (!consumed.contains(candidate.extract) &&
          sameCrossLevelSupply(leader, candidate))
        group.push_back(&candidate);
    // One physical supply must eliminate at least two dynamic decode edges.
    if (group.size() < 2)
      continue;

    auto input = mlir::dyn_cast<riscv::ValueType>(
        leader.outerField.getResult().getType());
    auto localValue = input ? localValueForRVVSupply(rewriter, input)
                            : std::optional<riscv::ValueType>();
    auto element = input
                       ? mlir::dyn_cast<mlir::IntegerType>(input.getElementType())
                       : mlir::IntegerType();
    auto elements = input ? positiveProduct(input.getShape().asArrayRef())
                          : std::optional<int64_t>();
    if (!localValue || !element || element.isSigned() ||
        element.getWidth() % 8 || !elements || *elements <= 0)
      continue;
    if (*elements >
        std::numeric_limits<int64_t>::max() / (element.getWidth() / 8))
      continue;
    const int64_t bytes = *elements * (element.getWidth() / 8);
    const int64_t owner = leader.parent.getResult().getType().getDomain().getDomainId();
    const int64_t lifetime =
        leader.point.getResult().getType().getDomain().getDomainId();

    leader.outerField->moveBefore(leader.loop);
    rewriter.setInsertionPoint(leader.loop);
    auto decoded = riscv::BinaryOp::create(rewriter,
        leader.outerField.getLoc(), input, leader.outerField.getResult(),
        leader.mask, "and", riscv_internal::unselectedLeaf(rewriter));
    riscv_internal::copyOrigin(leader.decode, decoded);
    auto allocationBytes = mlir::arith::ConstantIndexOp::create(rewriter,
        leader.outerField.getLoc(), bytes);
    auto storageType = riscv::LocalType::get(
        rewriter.getContext(), input.getElementType(), input.getShape(),
        input.getAxisIds(), bytes, std::max<int64_t>(8, element.getWidth() / 8),
        nextAlias++, "pack", owner, nextBirth++, lifetime, "physical-share");
    auto allocation = riscv::LocalAllocOp::create(rewriter,
        leader.outerField.getLoc(), storageType, allocationBytes);
    auto logicalElements = mlir::arith::ConstantIndexOp::create(rewriter,
        leader.outerField.getLoc(), *elements);
    auto binding = riscv::LocalBindOp::create(rewriter,
        leader.outerField.getLoc(), *localValue, allocation.getResult(),
        logicalElements, *riscv_internal::valueExtentsAt(rewriter, leader.loop, *localValue));
    auto stored = riscv::RVVLocalMaterializeOp::create(rewriter,
        leader.outerField.getLoc(), decoded.getResult(), binding.getResult(),
        riscv_internal::leaf(
            rewriter, "transfer", "local-materialize",
            "rvv.local-materialize", "rvv.local-materialize",
            input.getLayout().getRegisterGroups(), 0, 0, 0, "none", "exact",
            {}, bytes));
    riscv_internal::copyOrigin(leader.outerField, allocation);
    riscv_internal::copyOrigin(leader.outerField, binding);
    riscv_internal::copyOrigin(leader.outerField, stored);

    for (CrossLevelEncodedSupply *candidate : group) {
      rewriter.setInsertionPoint(candidate->decode);
      auto loaded = riscv::LocalLoadOp::create(rewriter,
          candidate->decode.getLoc(), candidate->decode.getResult().getType(),
          binding.getResult(), candidate->localIndex,
          riscv_internal::leaf(rewriter, "transfer", "local-load",
                               "local.load.element", "local.load.element", 0,
                               0));
      riscv_internal::copyOrigin(candidate->decode, loaded);
      candidate->decode.getResult().replaceAllUsesWith(loaded.getResult());
      consumed.insert(candidate->extract);
      rewriter.eraseOp(candidate->decode);
      rewriter.eraseOp(candidate->extract);
      if (candidate->innerField.getResult().use_empty())
        rewriter.eraseOp(candidate->innerField);
    }
  }
}

mlir::IntegerAttr directInteger(mlir::Value value) {
  if (!value.getDefiningOp<riscv::ConstantOp>() &&
      !value.getDefiningOp<mlir::arith::ConstantOp>()) return {};
  if (auto number = riscv_internal::constantInt(value))
    return mlir::IntegerAttr::get(mlir::IntegerType::get(value.getContext(), 64), *number);
  return {};
}

bool isSameWidthAffineByteIndex(mlir::Value value, mlir::IntegerType element,
                                unsigned &remaining, unsigned depth = 0) {
  if (!remaining || depth > 24 ||
      riscv_internal::logicalElement(value.getType()) != element)
    return false;
  --remaining;
  if (!mlir::isa<riscv::ValueType>(value.getType()))
    return true; // An existing scalar value is uniform, including its wrap.
  if (directInteger(value) || value.getDefiningOp<riscv::IotaOp>())
    return true;
  auto *producer = value.getDefiningOp();
  if (mlir::isa_and_nonnull<riscv::ConvertLayoutOp,
                            riscv::RVVAxisBroadcastOp>(producer) &&
      mlir::isMemoryEffectFree(producer))
    return isSameWidthAffineByteIndex(producer->getOperand(0), element,
                                      remaining, depth + 1);
  auto binary = mlir::dyn_cast_or_null<riscv::BinaryOp>(producer);
  if (!binary || (binary.getKind() != "add" && binary.getKind() != "sub" &&
                  binary.getKind() != "mul"))
    return false;
  if (binary.getKind() == "mul") {
    auto lhs = directInteger(binary.getLhs());
    auto rhs = directInteger(binary.getRhs());
    if ((!lhs || lhs.getInt() <= 0) && (!rhs || rhs.getInt() <= 0))
      return false;
  }
  return isSameWidthAffineByteIndex(binary.getLhs(), element, remaining, depth + 1) &&
         isSameWidthAffineByteIndex(binary.getRhs(), element, remaining, depth + 1);
}

bool isAlignedUnsignedByteBase(mlir::Value value, mlir::IntegerType element,
                               int64_t divisor, unsigned depth = 0) {
  if (divisor == 1)
    return true;
  if (depth > 24 || value.getType() != element)
    return false;
  if (auto constant = directInteger(value))
    return constant.getInt() % divisor == 0;
  auto binary = value.getDefiningOp<riscv::BinaryOp>();
  if (!binary || binary.getLhs().getType() != element ||
      binary.getRhs().getType() != element)
    return false;
  auto aligned = [&](mlir::Value operand, int64_t multiple) {
    return isAlignedUnsignedByteBase(operand, element, multiple, depth + 1);
  };
  if (binary.getKind() == "add" || binary.getKind() == "sub")
    return aligned(binary.getLhs(), divisor) && aligned(binary.getRhs(), divisor);
  if (binary.getKind() == "mul") {
    if (auto factor = directInteger(binary.getRhs()))
      return aligned(binary.getLhs(), divisor / std::gcd(divisor, factor.getInt()));
    if (auto factor = directInteger(binary.getLhs()))
      return aligned(binary.getRhs(), divisor / std::gcd(divisor, factor.getInt()));
  }
  return false;
}

mlir::LogicalResult selectByteWindows(mlir::ModuleOp module,
                                      mlir::IRRewriter &rewriter) {
  llvm::SmallVector<riscv::RVVByteGatherOp> gathers;
  module.walk([&](riscv::RVVByteGatherOp gather) { gathers.push_back(gather); });
  for (riscv::RVVByteGatherOp gather : gathers) {
    auto kernel = gather->getParentOfType<riscv::KernelOp>();
    auto result = gather.getResult().getType();
    auto layout = result.getLayout();
    auto shape = result.getShape().asArrayRef();
    auto axes = result.getAxisIds().asArrayRef();
    if (kernel.getResourcesMaterialized() || layout.getValidity() != "full" ||
        !llvm::equal(shape, layout.getLaneFactors().asArrayRef()))
      continue;
    bool singleVector = true;
    for (auto factors : {layout.getTimeFactors(), layout.getReplicaFactors(),
                         layout.getFragmentFactors(), layout.getLocalFactors()})
      singleVector &= llvm::all_of(factors.asArrayRef(),
                                  [](int64_t factor) { return factor == 1; });
    if (!singleVector)
      continue;
    auto element = mlir::cast<mlir::IntegerType>(
        gather.getByteOffsets().getType().getElementType());
    unsigned remaining = 64;
    if (!isSameWidthAffineByteIndex(gather.getByteOffsets(), element, remaining))
      continue;
    auto affine = analyzeReplicaAffineIndex(gather.getByteOffsets());
    if (!affine || affine->axisCoefficients.size() != axes.size())
      continue;
    int64_t width = 1;
    size_t suffix = shape.size();
    while (suffix && shape[suffix - 1] > 0 &&
           affine->axisCoefficients.lookup(axes[suffix - 1]) == width) {
      if (!checkedScale(width, shape[suffix - 1], width))
        break;
      --suffix;
    }
    // This relation packs contiguous multi-byte windows, not arbitrary scalar
    // gathers.  Each added window costs a unit load and at most one slide.
    if (width < 2 || (width & (width - 1)))
      continue;
    auto count = positiveProduct(shape.take_front(suffix));
    if (!count || *count > 4 || *count * width != layout.getVl())
      continue;
    llvm::SmallVector<int64_t> offsets;
    int64_t end = 0;
    const int64_t domain = int64_t{1} << element.getWidth();
    for (int64_t window = 0; window < *count; ++window) {
      int64_t coordinate = window, offset = 0;
      bool valid = true;
      for (size_t position = suffix; position > 0; --position) {
        const size_t axis = position - 1;
        int64_t term = 0;
        valid &= checkedScale(coordinate % shape[axis],
                              affine->axisCoefficients.lookup(axes[axis]), term) &&
                 checkedAdd(offset, term, offset);
        coordinate /= shape[axis];
      }
      if (!valid || offset < end || offset % width || offset > domain - width)
        break;
      offsets.push_back(offset);
      end = offset + width;
    }
    if (offsets.size() != static_cast<size_t>(*count))
      continue;
    rewriter.setInsertionPoint(gather);
    auto base = materializeScalarAffineComponent(gather.getByteOffsets(), gather, rewriter);
    if (mlir::failed(base))
      return gather.emitError("proven affine byte index has no scalar component");
    if ((*base).getType() != element ||
        !isAlignedUnsignedByteBase(*base, element, width))
      continue;
    // Window starts retain the original unsigned wrap.  Alignment to a
    // power-of-two width proves that no individual unit load crosses that
    // integer domain boundary, so exactly the original bytes are read.
    llvm::SmallVector<mlir::Value> bases;
    for (int64_t offset : offsets) {
      if (offset == 0) {
        bases.push_back(*base);
        continue;
      }
      auto constant = riscv::ConstantOp::create(rewriter,
          gather.getLoc(), element, rewriter.getIntegerAttr(element, offset));
      auto start = riscv::BinaryOp::create(rewriter,
          gather.getLoc(), element, *base, constant.getResult(), "add",
          riscv_internal::unselectedLeaf(rewriter));
      riscv_internal::copyOrigin(gather, start);
      bases.push_back(start.getResult());
    }
    const int64_t temporary = *count == 1 ? 0 : layout.getRegisterGroups();
    auto windows = riscv::RVVByteWindowsLoadOp::create(rewriter,
        gather.getLoc(), result, gather.getSource(), bases, width,
        makeAccess(rewriter, "unit", "natural", 1),
        riscv_internal::leaf(rewriter, "rvv", "byte-windows-load",
                             "rvv.byte-windows-pack", "rvv.byte-windows-pack",
                             0, layout.getRegisterGroups(), temporary));
    riscv_internal::copyOrigin(gather, windows);
    gather.getResult().replaceAllUsesWith(windows.getResult());
    rewriter.eraseOp(gather);
  }
  return mlir::success();
}

bool sameWindowCoordinates(riscv::ValueType lhs, riscv::ValueType rhs) {
  if (!lhs || !rhs || lhs.getShape() != rhs.getShape() ||
      lhs.getAxisIds() != rhs.getAxisIds())
    return false;
  auto left = lhs.getLayout();
  auto right = rhs.getLayout();
  // This proves a logical index relation. Different legal issue widths do
  // not change lane/width or lane%width. The selected result below separately
  // requires a single executable vector; crossed conversions must be pure.
  return left.getValidity() == "full" && right.getValidity() == "full";
}

mlir::Value stripUnsignedWindowCasts(mlir::Value value) {
  for (unsigned depth = 0; depth < 16; ++depth) {
    auto *producer = value.getDefiningOp();
    auto result = mlir::dyn_cast<riscv::ValueType>(value.getType());
    if (!producer || !result || producer->getNumOperands() != 1)
      return value;
    auto input = mlir::dyn_cast<riscv::ValueType>(producer->getOperand(0).getType());
    if (!sameWindowCoordinates(input, result))
      return value;
    auto from = mlir::dyn_cast<mlir::IntegerType>(input.getElementType());
    auto to = mlir::dyn_cast<mlir::IntegerType>(result.getElementType());
    if (!from || !to || !from.isUnsigned() || !to.isUnsigned())
      return value;
    if (auto conversion = mlir::dyn_cast<riscv::ConvertLayoutOp>(producer)) {
      if (from != to || conversion.getConversion().getEffect() != "pure")
        return value;
    } else if (mlir::isa<riscv::CastOp, riscv::WidenOp>(producer)) {
      if (from.getWidth() > to.getWidth()) {
        auto relation = riscv_internal::analyzeRegularIndexRelation(producer->getOperand(0));
        auto elements = positiveProduct(input.getShape().asArrayRef());
        if (!relation || !elements || relation->dynamicBase || relation->base < 0 ||
            relation->stride != 1 || relation->repeat != 1 || to.getWidth() > 64 ||
            static_cast<__int128>(relation->base) + *elements >
                (static_cast<__int128>(1) << to.getWidth()))
          return value;
      }
    } else {
      return value;
    }
    value = producer->getOperand(0);
  }
  return {};
}

bool isTwoWindowCoordinate(mlir::Value value, llvm::StringRef kind,
                           int64_t width, riscv::ValueType result) {
  value = stripUnsignedWindowCasts(value);
  if (auto rename = value ? value.getDefiningOp<riscv::ReshapeOp>() : riscv::ReshapeOp()) {
    auto input = rename.getInput().getType();
    if (sameWindowCoordinates(rename.getResult().getType(), result) &&
        input.getShape() == result.getShape() &&
        input.getLayout().getValidity() == "full" &&
        llvm::equal(rename.getOrder(), input.getAxisIds().asArrayRef()))
      return isTwoWindowCoordinate(rename.getInput(), kind, width, input);
    return false;
  }
  auto binary = value ? value.getDefiningOp<riscv::BinaryOp>() : riscv::BinaryOp();
  auto divisor = binary ? directInteger(binary.getRhs()) : mlir::IntegerAttr();
  if (!binary || binary.getKind() != kind || !divisor || divisor.getInt() != width)
    return false;
  auto ramp = stripUnsignedWindowCasts(binary.getLhs());
  auto rampType = ramp ? mlir::dyn_cast<riscv::ValueType>(ramp.getType()) : riscv::ValueType();
  if (!sameWindowCoordinates(rampType, result)) return false;
  while (auto rename = ramp.getDefiningOp<riscv::ReshapeOp>()) {
    auto input = rename.getInput().getType();
    if (input.getShape() != rampType.getShape() || input.getLayout().getValidity() != "full" ||
        !llvm::equal(rename.getOrder(), input.getAxisIds().asArrayRef())) return false;
    ramp = stripUnsignedWindowCasts(rename.getInput());
    rampType = mlir::cast<riscv::ValueType>(ramp.getType());
  }
  auto iota = ramp ? ramp.getDefiningOp<riscv::IotaOp>() : riscv::IotaOp();
  auto type = iota ? iota.getResult().getType() : riscv::ValueType();
  auto element = type ? mlir::dyn_cast<mlir::IntegerType>(type.getElementType())
                      : mlir::IntegerType();
  return iota && element && element.isUnsigned() && element.getWidth() <= 32 &&
         iota.getStart() == 0 && iota.getEnd() == 2 * width &&
         2 * width <= (int64_t{1} << element.getWidth());
}

struct TwoWindowByteRelation {
  mlir::Value first;
  mlir::Value second;
  int64_t width = 0;
};

std::optional<TwoWindowByteRelation>
matchTwoWindowByteIndex(mlir::Value scaled, mlir::Value payload,
                        riscv::ValueType result) {
  auto multiply = scaled.getDefiningOp<riscv::BinaryOp>();
  if (!multiply || multiply.getKind() != "mul")
    return std::nullopt;
  mlir::Value selected = multiply.getLhs();
  auto widthAttr = directInteger(multiply.getRhs());
  if (!widthAttr) {
    selected = multiply.getRhs();
    widthAttr = directInteger(multiply.getLhs());
  }
  auto type = mlir::dyn_cast<riscv::ValueType>(scaled.getType());
  auto element = type ? mlir::dyn_cast<mlir::IntegerType>(type.getElementType())
                      : mlir::IntegerType();
  const int64_t width = widthAttr ? widthAttr.getInt() : 0;
  if (!element || !element.isUnsigned() ||
      (element.getWidth() != 16 && element.getWidth() != 32) ||
      width < 2 || width > (int64_t{1} << (element.getWidth() - 1)) ||
      (width & (width - 1)) || result.getShape().size() != 1 ||
      result.getShape()[0] != 2 * width ||
      !isTwoWindowCoordinate(payload, "mod", width, type))
    return std::nullopt;
  auto sum = selected.getDefiningOp<riscv::BinaryOp>();
  if (!sum || sum.getKind() != "add" || sum.getResult().getType() != type)
    return std::nullopt;
  for (unsigned order = 0; order < 2; ++order) {
    auto first = sum->getOperand(order).getDefiningOp<riscv::BinaryOp>();
    auto second = sum->getOperand(1 - order).getDefiningOp<riscv::BinaryOp>();
    if (!first || !second || first.getKind() != "mul" || second.getKind() != "mul")
      continue;
    auto scalarAndCoordinate = [&](riscv::BinaryOp product) {
      return product.getLhs().getType() == element
                 ? std::pair(product.getLhs(), product.getRhs())
                 : std::pair(product.getRhs(), product.getLhs());
    };
    auto [firstBase, inverse] = scalarAndCoordinate(first);
    auto [secondBase, half] = scalarAndCoordinate(second);
    auto subtract = inverse.getDefiningOp<riscv::BinaryOp>();
    auto one = subtract ? directInteger(subtract.getLhs()) : mlir::IntegerAttr();
    if (firstBase.getType() != element || secondBase.getType() != element ||
        first.getResult().getType() != type || second.getResult().getType() != type ||
        !subtract || subtract.getKind() != "sub" || !one || one.getInt() != 1 ||
        !isTwoWindowCoordinate(subtract.getRhs(), "div", width, type) ||
        !isTwoWindowCoordinate(half, "div", width, type))
      continue;
    return TwoWindowByteRelation{firstBase, secondBase, width};
  }
  return std::nullopt;
}

void selectTwoWindowByteLookups(mlir::ModuleOp module,
                                mlir::IRRewriter &rewriter) {
  llvm::SmallVector<riscv::LookupOp> lookups;
  module.walk([&](riscv::LookupOp lookup) { lookups.push_back(lookup); });
  for (riscv::LookupOp lookup : lookups) {
    if (lookup->hasAttr("weft.riscv.lookup_storage_offsets")) continue;
    auto result = mlir::dyn_cast<riscv::ValueType>(lookup.getResult().getType());
    auto storage = mlir::dyn_cast<riscv::MemDescType>(lookup.getTable().getType());
    auto sum = lookup.getIndices().getDefiningOp<riscv::BinaryOp>();
    auto byte = result ? mlir::dyn_cast<mlir::IntegerType>(result.getElementType())
                       : mlir::IntegerType();
    auto kernel = lookup->getParentOfType<riscv::KernelOp>();
    if (!kernel || kernel.getResourcesMaterialized() || !result || !byte ||
        byte.isSignless() || byte.getWidth() != 8 || !storage ||
        storage.getStorageBits() != 8 || storage.getElements() != 1 ||
        !riscv::hasContiguousDenseStorage(storage) ||
        (storage.getAccess() != "read" && storage.getAccess() != "readwrite") ||
        lookup.getAccess().getForm() != "indexed" || !sum || sum.getKind() != "add")
      continue;
    auto layout = result.getLayout();
    if (!riscv::supportsRVVLayout(kernel.getTarget(), layout) ||
        layout.getValidity() != "full" ||
        !llvm::equal(result.getShape().asArrayRef(), layout.getLaneFactors().asArrayRef()))
      continue;
    bool singleVector = true;
    for (auto factors : {layout.getTimeFactors(), layout.getReplicaFactors(),
                         layout.getFragmentFactors(), layout.getLocalFactors()})
      singleVector &= llvm::all_of(factors.asArrayRef(),
                                  [](int64_t factor) { return factor == 1; });
    if (!singleVector)
      continue;
    auto relation = matchTwoWindowByteIndex(sum.getLhs(), sum.getRhs(), result);
    if (!relation)
      relation = matchTwoWindowByteIndex(sum.getRhs(), sum.getLhs(), result);
    if (!relation || 2 * relation->width != layout.getVl())
      continue;
    // half = lane / width is exactly 0 or 1 and payload = lane % width.
    // Each wrapped base*width is aligned within the unsigned index domain;
    // adding a payload below width therefore cannot wrap inside a unit load.
    rewriter.setInsertionPoint(lookup);
    auto element = relation->first.getType();
    auto width = riscv::ConstantOp::create(rewriter,
        lookup.getLoc(), element, rewriter.getIntegerAttr(element, relation->width));
    llvm::SmallVector<mlir::Value> bases;
    for (mlir::Value index : {relation->first, relation->second}) {
      auto base = riscv::BinaryOp::create(rewriter,
          lookup.getLoc(), element, index, width.getResult(), "mul",
          riscv_internal::unselectedLeaf(rewriter));
      riscv_internal::copyOrigin(lookup, base);
      bases.push_back(base.getResult());
    }
    auto windows = riscv::RVVByteWindowsLoadOp::create(rewriter,
        lookup.getLoc(), result, lookup.getTable(), bases, relation->width,
        makeAccess(rewriter, "unit", "natural", 1),
        riscv_internal::leaf(rewriter, "rvv", "byte-windows-load",
                             "rvv.byte-windows-pack", "rvv.byte-windows-pack",
                             0, layout.getRegisterGroups(), layout.getRegisterGroups()));
    riscv_internal::copyOrigin(lookup, windows);
    rewriter.replaceOp(lookup, windows.getResult());
  }
}

mlir::LogicalResult selectByteProjections(mlir::ModuleOp module,
                                         mlir::IRRewriter &rewriter) {
  llvm::SmallVector<mlir::Operation *> roots;
  module.walk([&](mlir::Operation *operation) {
    if (auto mask = mlir::dyn_cast<riscv::BinaryOp>(operation)) {
      auto constant = directInteger(mask.getRhs());
      if (mask.getKind() == "and" && constant && constant.getInt() == 255)
        roots.push_back(operation);
    } else if (auto narrow = mlir::dyn_cast<riscv::NarrowOp>(operation)) {
      if (riscv_internal::logicalElement(narrow.getResult().getType()).isUnsignedInteger(8) &&
          !narrow.getSaturate() && narrow.getRounding() == "rtz")
        roots.push_back(operation);
    }
  });
  for (mlir::Operation *root : roots) {
    auto kernel = root->getParentOfType<riscv::KernelOp>();
    auto result = mlir::dyn_cast<riscv::ValueType>(root->getResult(0).getType());
    auto resultElement = result ? mlir::dyn_cast<mlir::IntegerType>(result.getElementType())
                                : mlir::IntegerType();
    if (!kernel || kernel.getResourcesMaterialized() || !result || !resultElement ||
        !resultElement.isUnsigned() || result.getLayout().getCarrier() != "rvv" ||
        result.getLayout().getValidity() != "full")
      continue;
    mlir::Value input = root->getOperand(0);
    llvm::SmallVector<mlir::Operation *> chain;
    mlir::Value bitShift;
    if (auto shift = input.getDefiningOp<riscv::BinaryOp>();
        shift && shift.getKind() == "shr" && input.hasOneUse()) {
      bitShift = shift.getRhs();
      chain.push_back(shift);
      input = shift.getLhs();
    }
    for (unsigned depth = 0; depth < 3 && input.hasOneUse(); ++depth) {
      mlir::Operation *conversion = input.getDefiningOp();
      if (!mlir::isa_and_nonnull<riscv::WidenOp, riscv::NarrowOp>(conversion))
        break;
      if (auto narrow = mlir::dyn_cast<riscv::NarrowOp>(conversion))
        if (narrow.getSaturate() || narrow.getRounding() != "rtz" ||
            !riscv_internal::logicalElement(narrow.getResult().getType()).isUnsignedInteger(16))
          break;
      auto before = mlir::dyn_cast<mlir::IntegerType>(
          riscv_internal::logicalElement(conversion->getOperand(0).getType()));
      auto after = mlir::dyn_cast<mlir::IntegerType>(
          riscv_internal::logicalElement(input.getType()));
      if (!before || !after || !before.isUnsigned() || !after.isUnsigned())
        break;
      chain.push_back(conversion);
      input = conversion->getOperand(0);
    }
    auto wordType = mlir::dyn_cast<riscv::ValueType>(input.getType());
    auto word = wordType ? mlir::dyn_cast<mlir::IntegerType>(wordType.getElementType())
                         : mlir::IntegerType();
    mlir::Operation *read = input.getDefiningOp();
    if (!read || !input.hasOneUse() || !word || !word.isUnsigned() ||
        (word.getWidth() != 16 && word.getWidth() != 32) ||
        wordType.getShape() != result.getShape() ||
        wordType.getAxisIds() != result.getAxisIds() || read->getBlock() != root->getBlock())
      continue;
    // Shifts after an intervening narrowing may discard bits before the byte
    // selection.  Only zero-extension chains can move a nonzero byte selector.
    if (bitShift && llvm::any_of(chain, [](mlir::Operation *operation) {
          return mlir::isa<riscv::NarrowOp>(operation);
        }))
      continue;
    mlir::Value source, indices;
    if (auto extract = mlir::dyn_cast<riscv::ExtractOp>(read)) {
      auto field = extract.getInput().getDefiningOp<riscv::FieldOp>();
      auto type = extract.getInput().getType();
      auto facts = field ? riscv_internal::fieldFacts(field) : riscv_internal::FieldFacts();
      if (!field || type.getShape().size() != 1 || type.getShape()[0] <= 0 ||
          type.getLayout().getCarrier() != "local" || facts.mapping != "natural" ||
          facts.bitOffset % 8 || facts.storageBits / word.getWidth() != type.getShape()[0] ||
          facts.storageBits % word.getWidth() ||
          extract.getSelectors().size() != 1 || extract.getIndices().size() != 1 ||
          mlir::cast<mlir::StringAttr>(extract.getSelectors()[0]).getValue() != "gather")
        continue;
      auto encoding = mlir::dyn_cast<kernel::EncodingType>(
          riscv_internal::logicalElement(field.getOwner().getType()));
      auto declaration = encoding ? riscv_internal::findEncoding(field,
          riscv_internal::baseEncodingFamily(field, encoding)) : riscv::EncodingDeclOp();
      if (!declaration || declaration.getByteOrder() != "little")
        continue;
      source = extract.getInput();
      indices = extract.getIndices()[0];
    } else if (auto lookup = mlir::dyn_cast<riscv::LookupOp>(read)) {
      auto memory = mlir::dyn_cast<riscv::MemDescType>(lookup.getTable().getType());
      if (!memory || mlir::cast<kernel::EncodingType>(memory.getEncoding()).getKind() != "dense" ||
          memory.getShape().size() != 1 || memory.getStrides()[0] != 1 ||
          memory.getStorageBits() != word.getWidth())
        continue;
      source = lookup.getTable();
      indices = lookup.getIndices();
    } else {
      continue;
    }
    auto indexType = mlir::dyn_cast<riscv::ValueType>(indices.getType());
    auto indexElement = indexType ? mlir::dyn_cast<mlir::IntegerType>(indexType.getElementType())
                                  : mlir::IntegerType();
    if (!indexElement || !indexElement.isUnsigned() ||
        (indexElement.getWidth() != 16 && indexElement.getWidth() != 32) ||
        indexType.getShape() != result.getShape() || indexType.getAxisIds() != result.getAxisIds() ||
        indexType.getLayout().getCarrier() != "rvv" ||
        indexType.getLayout().getValidity() != "full")
      continue;
    bool ordered = true;
    unsigned remaining = 256;
    for (mlir::Operation *cursor = read->getNextNode(); cursor != root;
         cursor = cursor->getNextNode()) {
      if (!cursor || !remaining-- || cursor->getNumRegions() ||
          !canMoveReadBefore(cursor)) {
        ordered = false;
        break;
      }
    }
    if (!ordered)
      continue;

    mlir::Value byteSelector;
    int64_t constantByte = 0;
    llvm::SmallVector<mlir::Operation *> selectorProjections;
    if (bitShift) {
      mlir::Value selector = bitShift;
      for (unsigned depth = 0; depth < 4; ++depth) {
        auto *operation = selector.getDefiningOp();
        if (!mlir::isa_and_nonnull<riscv::RVVAxisBroadcastOp, riscv::ConvertLayoutOp>(operation) ||
            !mlir::isMemoryEffectFree(operation))
          break;
        selectorProjections.push_back(operation);
        selector = operation->getOperand(0);
      }
      if (auto constant = directInteger(selector)) {
        if (constant.getInt() < 0 || constant.getInt() % 8 ||
            constant.getInt() > static_cast<int64_t>(word.getWidth()) - 8)
          continue;
        constantByte = constant.getInt() / 8;
      } else {
        auto multiply = selector.getDefiningOp<riscv::BinaryOp>();
        auto factor = multiply ? directInteger(multiply.getRhs()) : mlir::IntegerAttr();
        if (!multiply || !factor ||
            !((multiply.getKind() == "mul" && factor.getInt() == 8) ||
              (multiply.getKind() == "shl" && factor.getInt() == 3)))
          continue;
        byteSelector = multiply.getLhs();
        auto range = riscv_internal::integerRange(byteSelector);
        if (byteSelector.getType() != selector.getType() || !range || range->minimum < 0 ||
            range->maximum >= static_cast<int64_t>(word.getWidth() / 8))
          continue;
      }
    }
    if (byteSelector && riscv_internal::logicalElement(byteSelector.getType()) != indexElement)
      continue;
    auto byteElement = mlir::IntegerType::get(rewriter.getContext(), 8, mlir::IntegerType::Unsigned);
    auto byteType = riscv::ValueType::get(rewriter.getContext(), byteElement,
                                         result.getShape(), result.getAxisIds(), result.getLayout());
    auto layout = riscv_internal::projectLayout(rewriter, byteType, indexType.getLayout(), kernel.getTarget());
    if (!layout || !riscv::supportsRVVLayout(kernel.getTarget(), layout) ||
        !kernel.getTarget().getHasIndexedMemory())
      continue;
    byteType = mlir::cast<riscv::ValueType>(riscv_internal::withLayout(byteType, layout));
    // The widening back to the observed value must preserve the original
    // consumer representation, not silently introduce a repack.
    auto observedLayout = riscv_internal::projectLayout(rewriter, result, layout, kernel.getTarget());
    if (!observedLayout || observedLayout != result.getLayout())
      continue;
    rewriter.setInsertionPoint(root);
    auto factor = riscv::ConstantOp::create(rewriter, root->getLoc(), indexElement,
        rewriter.getIntegerAttr(indexElement, word.getWidth() / 8));
    mlir::Value offsets = riscv::BinaryOp::create(rewriter, root->getLoc(), indexType,
        indices, factor.getResult(), "mul", riscv_internal::unselectedLeaf(rewriter));
    riscv_internal::copyOrigin(root, offsets.getDefiningOp());
    if (byteSelector) {
      for (mlir::Operation *projection : llvm::reverse(selectorProjections)) {
        auto *copy = rewriter.clone(*projection);
        copy->setOperand(0, byteSelector);
        byteSelector = copy->getResult(0);
      }
    } else if (constantByte) {
      byteSelector = riscv::ConstantOp::create(rewriter, root->getLoc(), indexElement,
          rewriter.getIntegerAttr(indexElement, constantByte));
    }
    if (byteSelector) {
      offsets = riscv::BinaryOp::create(rewriter, root->getLoc(), indexType,
          offsets, byteSelector, "add", riscv_internal::unselectedLeaf(rewriter));
      riscv_internal::copyOrigin(root, offsets.getDefiningOp());
    }
    auto gather = riscv::RVVByteGatherOp::create(rewriter, root->getLoc(), byteType,
        source, offsets, riscv::AccessAttr::get(rewriter.getContext(),
            "indexed", "natural", 1, indexElement.getWidth(), 0, 0, 0, 0, 0, 0, 0, 0, "none", 1),
        riscv_internal::leaf(rewriter, "rvv", "byte-gather", "rvv.byte-gather", "rvv.byte-gather", 0, 0));
    riscv_internal::copyOrigin(root, gather);
    mlir::Value replacement = gather.getResult();
    if (byteType != result) {
      auto widen = riscv::WidenOp::create(rewriter, root->getLoc(), result, replacement,
          riscv_internal::unselectedLeaf(rewriter));
      riscv_internal::copyOrigin(root, widen);
      replacement = widen.getResult();
    }
    root->getResult(0).replaceAllUsesWith(replacement);
    rewriter.eraseOp(root);
    for (mlir::Operation *operation : chain)
      rewriter.eraseOp(operation);
    rewriter.eraseOp(read);
  }
  // Recompose quotient/remainder byte addresses in the same unsigned ring:
  // ((base + (x >> k)) * 2^k) + (x & (2^k - 1)) = base * 2^k + x.
  // The two terms may have identical axis broadcasts around them.  Match only
  // a bounded projection chain and identical SSA/iota coordinates, not a
  // symbolic search.
  module.walk([&](riscv::RVVByteGatherOp gather) {
    if (gather->getParentOfType<riscv::KernelOp>().getResourcesMaterialized())
      return;
    auto sum = gather.getByteOffsets().getDefiningOp<riscv::BinaryOp>();
    auto scale = sum ? sum.getLhs().getDefiningOp<riscv::BinaryOp>() : riscv::BinaryOp();
    auto factor = scale ? directInteger(scale.getRhs()) : mlir::IntegerAttr();
    auto words = scale ? scale.getLhs().getDefiningOp<riscv::BinaryOp>() : riscv::BinaryOp();
    if (!sum || sum.getKind() != "add" || !scale || scale.getKind() != "mul" ||
        !factor || (factor.getInt() != 2 && factor.getInt() != 4) ||
        !words || words.getKind() != "add" || !sum.getResult().hasOneUse() ||
        !scale.getResult().hasOneUse())
      return;
    auto peel = [](mlir::Value value, llvm::SmallVectorImpl<mlir::Operation *> &path) {
      for (unsigned depth = 0; depth < 4; ++depth) {
        auto *operation = value.getDefiningOp();
        if (!mlir::isa_and_nonnull<riscv::RVVAxisBroadcastOp, riscv::ConvertLayoutOp>(operation) ||
            !mlir::isMemoryEffectFree(operation))
          break;
        path.push_back(operation);
        value = operation->getOperand(0);
      }
      return value;
    };
    llvm::SmallVector<mlir::Operation *> remainderPath;
    auto remainder = peel(sum.getRhs(), remainderPath).getDefiningOp<riscv::BinaryOp>();
    auto mask = remainder ? directInteger(remainder.getRhs()) : mlir::IntegerAttr();
    if (!remainder || remainder.getKind() != "and" || !mask ||
        mask.getInt() != factor.getInt() - 1)
      return;
    for (unsigned side = 0; side != 2; ++side) {
      llvm::SmallVector<mlir::Operation *> quotientPath;
      mlir::Value projected = words->getOperand(side);
      auto quotient = peel(projected, quotientPath).getDefiningOp<riscv::BinaryOp>();
      auto shift = quotient ? directInteger(quotient.getRhs()) : mlir::IntegerAttr();
      auto sameCoordinate = [](mlir::Value lhs, mlir::Value rhs) {
        if (lhs == rhs)
          return true;
        auto first = lhs.getDefiningOp<riscv::IotaOp>();
        auto second = rhs.getDefiningOp<riscv::IotaOp>();
        return first && second && lhs.getType() == rhs.getType() &&
               first.getStart() == second.getStart() && first.getEnd() == second.getEnd();
      };
      if (!quotient || quotient.getKind() != "shr" || !shift ||
          shift.getInt() != (factor.getInt() == 2 ? 1 : 2) ||
          !sameCoordinate(quotient.getLhs(), remainder.getLhs()) ||
          quotient.getLhs().getType() != quotient.getResult().getType() ||
          riscv_internal::logicalElement(quotient.getLhs().getType()) !=
              gather.getByteOffsets().getType().getElementType())
        continue;
      rewriter.setInsertionPoint(sum);
      mlir::Value coordinate = quotient.getLhs();
      for (mlir::Operation *projection : llvm::reverse(quotientPath)) {
        auto *copy = rewriter.clone(*projection);
        copy->setOperand(0, coordinate);
        coordinate = copy->getResult(0);
      }
      mlir::Value base = words->getOperand(1 - side);
      auto byteBase = riscv::BinaryOp::create(rewriter, sum.getLoc(), base.getType(),
          base, scale.getRhs(), "mul", riscv_internal::unselectedLeaf(rewriter));
      auto recomposed = riscv::BinaryOp::create(rewriter, sum.getLoc(), sum.getResult().getType(),
          byteBase.getResult(), coordinate, "add", riscv_internal::unselectedLeaf(rewriter));
      riscv_internal::copyOrigin(sum, byteBase);
      riscv_internal::copyOrigin(sum, recomposed);
      sum.getResult().replaceAllUsesWith(recomposed.getResult());
      rewriter.eraseOp(sum);
      rewriter.eraseOp(scale);
      if (words.getResult().use_empty())
        rewriter.eraseOp(words);
      break;
    }
  });
  // A nested memory pass may have selected entry loads before the word decode
  // became a byte read.  Reuse the same direct-extension address rule on that
  // already-selected edge; this never appends a narrowing to a decoded chain.
  bool failed = false;
  module.walk([&](riscv::RVVIndexedEntryLoadOp entry) {
    if (entry->getParentOfType<riscv::KernelOp>().getResourcesMaterialized())
      return;
    auto offset = entry.getEntryOffsets().getDefiningOp<riscv::BinaryOp>();
    auto stride = offset ? directInteger(offset.getRhs()) : mlir::IntegerAttr();
    auto widen = offset ? offset.getLhs().getDefiningOp<riscv::WidenOp>() : riscv::WidenOp();
    if (!offset || !stride || !widen ||
        (offset.getKind() != "shl" && offset.getKind() != "mul") ||
        !riscv_internal::logicalElement(offset.getResult().getType()).isUnsignedInteger(32))
      return;
    const int64_t shift = stride.getInt();
    if ((offset.getKind() == "shl" && (shift < 0 || shift > 15 ||
         (int64_t{1} << shift) != entry.getEntryByteStride())) ||
        (offset.getKind() == "mul" && shift != entry.getEntryByteStride()))
      return;
    auto small = mlir::dyn_cast<mlir::IntegerType>(
        riscv_internal::logicalElement(widen.getInput().getType()));
    auto range = riscv_internal::integerRange(widen.getResult());
    if (!small || !small.isUnsigned() || (small.getWidth() != 8 && small.getWidth() != 16) ||
        !range || range->minimum < 0 || range->maximum >
            std::numeric_limits<uint16_t>::max() / entry.getEntryByteStride())
      return;
    rewriter.setInsertionPoint(entry);
    auto narrowed = materializeEntryByteOffsets(widen.getResult(), entry.getEntryByteStride(), entry, rewriter);
    if (mlir::failed(narrowed)) {
      failed = true;
      return;
    }
    entry.getEntryOffsetsMutable().assign(*narrowed);
    if (offset.getResult().use_empty())
      rewriter.eraseOp(offset);
  });
  return mlir::failure(failed);
}

class SelectRISCVMemoryByteProjectionsPass
    : public mlir::PassWrapper<SelectRISCVMemoryByteProjectionsPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SelectRISCVMemoryByteProjectionsPass)
  llvm::StringRef getArgument() const override {
    return "weft-riscv-select-memory-byte-projections";
  }
  llvm::StringRef getDescription() const override {
    return "Select observed-byte reads after consumer layout rematerialization";
  }
  void runOnOperation() override {
    mlir::IRRewriter rewriter(&getContext());
    if (mlir::failed(selectByteProjections(getOperation(), rewriter)) ||
        mlir::failed(selectByteWindows(getOperation(), rewriter))) {
      signalPassFailure();
      return;
    }
    selectTwoWindowByteLookups(getOperation(), rewriter);
  }
};

void projectScalarRecordFields(mlir::ModuleOp module,
                               mlir::IRRewriter &rewriter) {
  llvm::SmallVector<riscv::ExtractOp> extracts;
  module.walk([&](riscv::ExtractOp op) { extracts.push_back(op); });
  for (auto extract : extracts) {
    mlir::Value input = extract.getInput();
    llvm::SmallVector<riscv::ConvertLayoutOp> conversions;
    while (auto conversion = input.getDefiningOp<riscv::ConvertLayoutOp>()) {
      auto source = conversion.getInput().getType();
      auto result = conversion.getResult().getType();
      auto effect = conversion.getConversion().getEffect();
      if (source.getShape() != result.getShape() ||
          source.getAxisIds() != result.getAxisIds() ||
          (effect != "pure" && effect != "read"))
        break;
      conversions.push_back(conversion);
      input = conversion.getInput();
    }
    auto field = input.getDefiningOp<riscv::FieldOp>();
    auto load = field ? field.getOwner().getDefiningOp<riscv::LoadOp>() : riscv::LoadOp();
    auto owner = load ? mlir::dyn_cast<riscv::ValueType>(load.getResult().getType()) : riscv::ValueType();
    auto facts = field ? riscv_internal::fieldFacts(field) : riscv_internal::FieldFacts();
    if (!load || !owner || load.getSnapshotStorage() || facts.logicalRank < 0 ||
        !mlir::isa<kernel::EncodingType>(owner.getElementType()))
      continue;
    auto fieldType = extract.getInput().getType();
    const int64_t rank = fieldType.getShape().size() - facts.logicalRank;
    auto memory = load.getRegion().getType();
    if (rank <= 0 || memory.getInterleaveRows() != 0 ||
        memory.getShape().size() != static_cast<size_t>(rank + 1) ||
        owner.getShape().size() != memory.getShape().size() ||
        extract.getSelectors().size() != fieldType.getShape().size() ||
        extract.getIndices().size() < static_cast<size_t>(rank) ||
        riscv::readCrossesWrite(load, extract))
      continue;
    bool scalarRecords = true;
    for (int64_t i = 0; i < rank; ++i)
      scalarRecords &= mlir::cast<mlir::StringAttr>(extract.getSelectors()[i]).getValue() == "index" &&
                       !mlir::isa<riscv::ValueType>(extract.getIndices()[i].getType());
    if (!scalarRecords)
      continue;
    auto drop = [&](mlir::DenseI64ArrayAttr values) {
      return rewriter.getDenseI64ArrayAttr(values.asArrayRef().drop_front(rank));
    };
    auto project = [&](riscv::ValueType value) {
      auto axes = drop(value.getAxisIds());
      auto result = riscv::ValueType::get(rewriter.getContext(), value.getElementType(),
          drop(value.getShape()), axes, riscv_internal::unassignedLayout(rewriter, axes.asArrayRef()));
      // Removing record axes changes replicas and possibly lane ownership.
      // Re-project the carrier with target facts, including LMUL and residency;
      // retaining the old group's count describes registers that no longer exist.
      auto layout = riscv_internal::projectLayout(rewriter, result, value.getLayout(),
          extract->getParentOfType<riscv::KernelOp>().getTarget());
      return layout ? mlir::cast<riscv::ValueType>(riscv_internal::withLayout(result, layout)) : riscv::ValueType();
    };
    auto projectedOwner = project(owner);
    const bool scalarField = facts.logicalRank == 0;
    mlir::Type projectedFieldType = scalarField ? fieldType.getElementType() : mlir::Type(project(fieldType));
    if (!projectedOwner || !projectedFieldType) continue;
    rewriter.setInsertionPoint(extract);
    const int64_t alignment = std::gcd(memory.getAlignment(), memory.getStorageBits() / 8);
    auto descriptor = riscv::MemDescType::get(rewriter.getContext(), memory.getEncoding(),
        drop(memory.getShape()), drop(memory.getAxisIds()), drop(memory.getStrides()),
        drop(memory.getOrigins()), alignment, "slice", memory.getAccess(),
        memory.getAliasSet(), memory.getLayoutIdentity(), memory.getStorageBits(), memory.getElements(), 0);
    llvm::SmallVector<mlir::Attribute> selectors(rank, rewriter.getStringAttr("index"));
    selectors.push_back(rewriter.getStringAttr("all"));
    auto region = riscv::SliceOp::create(rewriter, extract.getLoc(), descriptor,
        load.getRegion(), extract.getIndices().take_front(rank), rewriter.getArrayAttr(selectors));
    auto record = riscv::LoadOp::create(rewriter, extract.getLoc(), projectedOwner,
        region, mlir::Value(), load.getAccess(), riscv_internal::unselectedLeaf(rewriter));
    auto projectedField = riscv::FieldOp::create(rewriter, extract.getLoc(), projectedFieldType,
        record.getResult(), field.getName(), field.getAccess(), field.getLeaf());
    riscv_internal::copyOrigin(extract, region);
    riscv_internal::copyOrigin(extract, record);
    riscv_internal::copyOrigin(extract, projectedField);
    if (scalarField) {
      rewriter.replaceOp(extract, projectedField.getResult());
    } else {
      extract.getInputMutable().assign(projectedField.getResult());
      llvm::SmallVector<mlir::Value> indices(extract.getIndices().drop_front(rank));
      extract.getIndicesMutable().assign(indices);
      extract.setSelectorsAttr(rewriter.getArrayAttr(extract.getSelectors().getValue().drop_front(rank)));
    }
    for (auto conversion : conversions)
      if (conversion.getResult().use_empty())
        rewriter.eraseOp(conversion);
    if (field.getResult().use_empty())
      rewriter.eraseOp(field);
  }
}

void selectScalarEntrySupplies(mlir::ModuleOp module,
                              mlir::IRRewriter &rewriter) {
  llvm::SmallVector<riscv::ConvertLayoutOp> conversions;
  module.walk([&](riscv::ConvertLayoutOp op) { conversions.push_back(op); });
  for (auto conversion : conversions) {
    auto entry = conversion.getInput().getDefiningOp<riscv::RVVIndexedEntryLoadOp>();
    auto kernel = conversion->getParentOfType<riscv::KernelOp>();
    if (!entry || !kernel || kernel.getResourcesMaterialized() ||
        !entry.getResult().hasOneUse() ||
        conversion.getConversion().getEffect() != "pure")
      continue;
    auto field = entry.getSource().getDefiningOp<riscv::FieldOp>();
    auto result = conversion.getResult().getType();
    auto layout = result.getLayout();
    auto element = mlir::dyn_cast<mlir::IntegerType>(result.getElementType());
    auto offsetType = entry.getEntryOffsets().getType();
    auto offsetInteger = mlir::dyn_cast<mlir::IntegerType>(offsetType);
    const auto ones = [](auto values) {
      return llvm::all_of(values, [](int64_t factor) { return factor == 1; });
    };
    // Byte offsets are already element offsets for an i8 payload. Keep the
    // selected memory read at its original position: only its carrier changes.
    // A vector read followed exclusively by scalar extraction costs one load,
    // N extracts and N-1 slides, while this supply needs N scalar byte loads.
    if (!field || !element || element.getWidth() != 8 || element.isSignless() ||
        (!offsetType.isIndex() && (!offsetInteger || !offsetInteger.isUnsigned())) ||
        field.getAccess().getMapping() != "natural" ||
        field.getAccess().getForm() != "unit" || field.getAccess().getBitOffset() % 8 ||
        mlir::cast<riscv::ValueType>(field.getResult().getType()).getShape().size() != 1 ||
        result.getShape().size() != 1 || result.getShape()[0] < 2 ||
        result.getShape()[0] != entry.getPayloadExtent() ||
        result.getAxisIds()[0] != entry.getPayloadAxis() ||
        layout.getCarrier() != "scalar" || layout.getValidity() != "full" ||
        layout.getReplicaFactors()[0] != result.getShape()[0] ||
        !ones(layout.getTimeFactors().asArrayRef()) ||
        !ones(layout.getLaneFactors().asArrayRef()) ||
        !ones(layout.getFragmentFactors().asArrayRef()) ||
        !ones(layout.getLocalFactors().asArrayRef()))
      continue;
    llvm::SmallVector<int64_t> partBases;
    for (int64_t lane = 0; lane < result.getShape()[0]; ++lane)
      partBases.push_back(lane);
    rewriter.setInsertionPoint(entry);
    auto scalar = riscv::RVVRegularRepeatScalarLoadOp::create(rewriter,
        entry.getLoc(), result, field.getResult(), entry.getSourceAxis(),
        entry.getPayloadAxis(), entry.getEntryOffsets(), result.getShape()[0], 1,
        rewriter.getDenseI64ArrayAttr(partBases), field.getAccess(),
        riscv_internal::leaf(rewriter, "scalar", "regular-repeat-scalar-load",
            "scalar.regular-repeat-load", "scalar.regular-repeat-load", 0, 0,
            0, 0, "none", "exact",
            {static_cast<int64_t>(entry.getSourceAxis()),
             static_cast<int64_t>(entry.getPayloadAxis()), result.getShape()[0], 1}));
    riscv_internal::copyOrigin(entry, scalar);
    rewriter.replaceOp(conversion, scalar.getResult());
    rewriter.eraseOp(entry);
  }
}

mlir::LogicalResult materializeLocalEntrySources(mlir::ModuleOp module,
                                                 mlir::IRRewriter &rewriter) {
  bool failed = false;
  module.walk([&](riscv::RVVIndexedEntryLoadOp entry) {
    if (entry->getParentOfType<riscv::KernelOp>().getResourcesMaterialized())
      return;
    auto value = mlir::dyn_cast<riscv::ValueType>(entry.getSource().getType());
    if (!value || value.getLayout().getCarrier() != "local" ||
        value.getShape().empty() || value.getShape().size() > 2 ||
        !riscv_internal::hasOwnedLocalStorage(entry.getSource()))
      return;
    // A local field snapshot may retain a real row coordinate. Bind that
    // storage directly; indexed-entry geometry keeps the row outside each
    // payload issue, just as it does for the original encoded field.
    if (value.getShape().size() == 2 &&
        value.getAxisIds()[1] == entry.getSourceAxis() && value.getShape()[0] > 1) {
      rewriter.setInsertionPoint(entry);
      auto view = riscv_internal::localView(rewriter, entry.getSource(), entry);
      if (mlir::failed(view)) {
        entry.emitError("indexed local row source has no owned descriptor binding");
        failed = true;
        return;
      }
      entry.getSourceMutable().assign(*view);
      return;
    }
    llvm::SmallVector<int64_t> units;
    int64_t sourceAxis = 0;
    for (auto [axis, extent] : llvm::zip(value.getAxisIds().asArrayRef(), value.getShape().asArrayRef())) {
      if (axis == entry.getSourceAxis()) {
        sourceAxis = axis;
        continue;
      }
      if (extent != 1) return;
      units.push_back(axis);
    }
    if (!sourceAxis) return;
    auto originalResult = entry.getResult().getType();
    auto resultLayout = originalResult.getLayout();
    for (auto [position, axis] : llvm::enumerate(originalResult.getAxisIds().asArrayRef()))
      if (llvm::is_contained(units, axis) &&
          (originalResult.getShape()[position] != 1 ||
           resultLayout.getTimeFactors()[position] != 1 || resultLayout.getLaneFactors()[position] != 1 ||
           resultLayout.getReplicaFactors()[position] != 1 || resultLayout.getFragmentFactors()[position] != 1 ||
           resultLayout.getLocalFactors()[position] != 1))
        return;
    rewriter.setInsertionPoint(entry);
    auto extents = riscv_internal::valueExtentsAt(rewriter, entry, value);
    if (mlir::failed(extents)) {
      entry.emitError("indexed local entry source has no actual extent binding");
      failed = true;
      return;
    }
    auto element = value.getElementType();
    std::string family;
    if (element.isIndex()) family = "i64";
    else if (auto integer = mlir::dyn_cast<mlir::IntegerType>(element))
      family = (integer.isUnsigned() ? "u" : "i") + std::to_string(integer.getWidth());
    else { llvm::raw_string_ostream stream(family); element.print(stream); }
    auto encoding = kernel::EncodingType::get(module.getContext(), family, "dense",
        "dense." + family, rewriter.getDenseI64ArrayAttr({}));
    auto bits = std::max(8u, riscv_internal::logicalBitWidth(element));
    auto one = mlir::arith::ConstantIndexOp::create(rewriter, entry.getLoc(), 1);
    llvm::SmallVector<int64_t> strides(value.getShape().size(), 1);
    llvm::SmallVector<mlir::Value> actualStrides(value.getShape().size(), one);
    if (value.getShape().size() == 2) {
      strides[0] = value.getShape()[1] > 0 ? value.getShape()[1] : 0;
      actualStrides[0] = (*extents)[1];
    }
    auto descriptor = riscv::MemDescType::get(module.getContext(), encoding,
        value.getShape(), value.getAxisIds(), rewriter.getDenseI64ArrayAttr(strides),
        rewriter.getDenseI64ArrayAttr(llvm::SmallVector<int64_t>(strides.size(), 0)),
        bits / 8, "local", "readwrite", -1, "dense." + family, bits, 1, 0);
    auto view = riscv::LocalViewOp::create(rewriter, entry.getLoc(), descriptor,
        entry.getSource(), *extents, actualStrides);
    riscv_internal::copyOrigin(entry, view);
    mlir::Value source = view;
    if (!units.empty()) {
      auto zero = mlir::arith::ConstantIndexOp::create(rewriter, entry.getLoc(), 0);
      llvm::SmallVector<mlir::Attribute> selectors;
      llvm::SmallVector<mlir::Value> indices;
      int64_t extent = 0;
      for (auto [axis, shape] : llvm::zip(value.getAxisIds().asArrayRef(), value.getShape().asArrayRef())) {
        bool unit = llvm::is_contained(units, axis);
        selectors.push_back(rewriter.getStringAttr(unit ? "index" : "all"));
        if (unit) indices.push_back(zero);
        else extent = shape;
      }
      auto sliceType = riscv::MemDescType::get(module.getContext(), encoding,
          rewriter.getDenseI64ArrayAttr({extent}), rewriter.getDenseI64ArrayAttr({sourceAxis}),
          rewriter.getDenseI64ArrayAttr({1}), rewriter.getDenseI64ArrayAttr({0}),
          bits / 8, "slice", "readwrite", -1, "dense." + family, bits, 1, 0);
      auto slice = riscv::SliceOp::create(rewriter, entry.getLoc(), sliceType,
          view, indices, rewriter.getArrayAttr(selectors));
      riscv_internal::copyOrigin(entry, slice);
      source = slice;
      auto project = [&](mlir::DenseI64ArrayAttr values) {
        llvm::SmallVector<int64_t> projected;
        for (auto [position, axis] : llvm::enumerate(originalResult.getAxisIds().asArrayRef()))
          if (!llvm::is_contained(units, axis)) projected.push_back(values[position]);
        return rewriter.getDenseI64ArrayAttr(projected);
      };
      auto axes = project(originalResult.getAxisIds());
      auto layout = riscv::LayoutAttr::get(module.getContext(), resultLayout.getCarrier(), axes,
          project(resultLayout.getTimeFactors()), project(resultLayout.getLaneFactors()),
          project(resultLayout.getReplicaFactors()), project(resultLayout.getFragmentFactors()),
          project(resultLayout.getLocalFactors()), resultLayout.getSew(), resultLayout.getLmulEighths(),
          resultLayout.getVl(), resultLayout.getRegisterGroups(), resultLayout.getValidity(),
          resultLayout.getReplicaGroup());
      auto reduced = riscv::ValueType::get(module.getContext(), originalResult.getElementType(),
          project(originalResult.getShape()), axes, layout);
      entry.getResult().setType(reduced);
      rewriter.setInsertionPointAfter(entry);
      auto restored = riscv::ReshapeOp::create(rewriter, entry.getLoc(), originalResult,
          entry.getResult(), axes, mlir::DenseI64ArrayAttr());
      riscv_internal::copyOrigin(entry, restored);
      entry.getResult().replaceAllUsesExcept(restored.getResult(), restored);
    }
    entry.getSourceMutable().assign(source);
  });
  module.walk([&](riscv::RVVIndexedEntryLoadOp entry) {
    if (entry->getParentOfType<riscv::KernelOp>().getResourcesMaterialized())
      return;
    auto offsets = mlir::dyn_cast<riscv::ValueType>(entry.getEntryOffsets().getType());
    const bool vectorEntries = offsets && offsets.getLayout().getCarrier() == "rvv";
    const auto choice = selectIndexedEntryPhysicalChoice(
        rewriter, entry.getResult().getType(), vectorEntries, entry.getSource(),
        entry.getEntryOffsets(), entry.getEntryByteStride());
    auto previous = entry.getLeaf();
    entry.setAccessAttr(choice.access);
    entry.setLeafAttr(riscv_internal::leaf(
        rewriter, choice.leaf.getEngine(), choice.leaf.getFamily(),
        choice.leaf.getInstruction(), choice.leaf.getSpelling(),
        previous.getOperandGroups(), previous.getResultGroups(),
        previous.getTemporaryGroups(), previous.getFragmentGroups(),
        previous.getMask(), previous.getTail(), previous.getParameters(),
        previous.getLocalBytes()));
  });
  return mlir::failure(failed);
}

mlir::FailureOr<riscv::ValueType> denseMemoryCarrier(
    mlir::Operation *operation, riscv::ValueType type, mlir::Builder &builder) {
  if (!type || type.getLayout().getCarrier() != "rvv") return type;
  auto before = type.getLayout();
  auto lanes = before.getLaneFactors().asArrayRef();
  if (before.getReplicaGroup() == 1 &&
      llvm::count_if(lanes, [](int64_t n) { return n > 1; }) <= 1)
    return type;
  auto kernel = operation->getParentOfType<riscv::KernelOp>();
  if (!kernel || kernel.getResourcesMaterialized())
    return operation->emitError("dense register access requires an unfrozen layout conversion"), mlir::failure();
  int64_t inner = lanes.size() - 1;
  while (inner >= 0 && lanes[inner] == 1) --inner;
  llvm::SmallVector<unsigned> splitAxes;
  for (int64_t axis = 0; axis < inner; ++axis)
    if (lanes[axis] > 1) splitAxes.push_back(axis);
  auto result = riscv_internal::splitRVVLaneAxes(builder, kernel.getTarget(), type, splitAxes);
  if (!result)
    return operation->emitError("dense memory requires a legal one-axis carrier conversion"), mlir::failure();
  return *result;
}

mlir::DenseI64ArrayAttr linearLocalStrides(mlir::Builder &builder, riscv::ValueType type) {
  llvm::SmallVector<int64_t> strides(type.getShape().size(), 1);
  for (size_t i = strides.size() - 1; i > 0; --i)
    strides[i - 1] = strides[i] * type.getShape()[i];
  return builder.getDenseI64ArrayAttr(strides);
}

std::optional<riscv::ValueType> linearLocalCarrier(
    mlir::Value memory, riscv::ValueType type, mlir::Operation *access, mlir::Builder &builder) {
  auto count = riscv::contiguousLocalElements(memory);
  auto descriptor = mlir::dyn_cast<riscv::MemDescType>(memory.getType());
  auto layout = type.getLayout();
  if (!count || descriptor.getShape() != type.getShape() || descriptor.getAxisIds() != type.getAxisIds() ||
      layout.getCarrier() != "rvv" || layout.getReplicaGroup() != 1 ||
      llvm::count_if(layout.getLaneFactors().asArrayRef(), [](int64_t n) { return n > 1; }) < 2)
    return std::nullopt;
  for (auto factors : {layout.getFragmentFactors(), layout.getLocalFactors()})
    if (llvm::any_of(factors.asArrayRef(), [](int64_t n) { return n != 1; })) return std::nullopt;
  size_t first = 0;
  while (layout.getLaneFactors()[first] == 1) ++first;
  size_t last = layout.getLaneFactors().size() - 1;
  while (layout.getLaneFactors()[last] == 1) --last;
  const size_t mergedCount = last - first + 1;
  auto mergedAxes = type.getAxisIds().asArrayRef().slice(first, mergedCount);
  // Merge only the adjacent lane interval. Replica axes outside that interval
  // remain independent parts: splitting the outer lanes instead would turn
  // each short vector into a separate architectural register. A Level point
  // on a merged axis would need a different active bound, so retain that edge.
  if (layout.getValidity() == "tail")
    for (mlir::Operation *scope = access; scope && scope->getBlock(); scope = scope->getParentOp()) {
      if (auto loop = mlir::dyn_cast<riscv::LoopOp>(scope);
          loop && llvm::is_contained(mergedAxes, loop.getDomain().getType().getAxisId()))
        return std::nullopt;
      for (mlir::Operation *previous = scope->getPrevNode(); previous; previous = previous->getPrevNode())
        if (auto point = mlir::dyn_cast<riscv::PhysicalPointOp>(previous);
            point && llvm::is_contained(mergedAxes, point.getType().getDomain().getAxisId()))
          return std::nullopt;
    }
  if (llvm::any_of(layout.getReplicaFactors().asArrayRef().slice(first, mergedCount),
                   [](int64_t n) { return n != 1; })) return std::nullopt;
  auto extent = riscv_internal::staticProduct(type.getShape().asArrayRef().slice(first, mergedCount));
  auto time = riscv_internal::staticProduct(layout.getTimeFactors().asArrayRef().slice(first, mergedCount));
  auto lanes = riscv_internal::staticProduct(layout.getLaneFactors().asArrayRef().slice(first, mergedCount));
  if (!extent || !time || !lanes || *extent / *lanes != *time || *extent % *lanes) return std::nullopt;
  auto merged = [&](mlir::DenseI64ArrayAttr values, int64_t middle) {
    llvm::SmallVector<int64_t> result(values.asArrayRef().take_front(first));
    result.push_back(middle);
    llvm::append_range(result, values.asArrayRef().drop_front(last + 1));
    return builder.getDenseI64ArrayAttr(result);
  };
  auto axes = merged(type.getAxisIds(), type.getAxisIds()[first]);
  auto flat = riscv::LayoutAttr::get(builder.getContext(), "rvv", axes,
      merged(layout.getTimeFactors(), *time), merged(layout.getLaneFactors(), *lanes),
      merged(layout.getReplicaFactors(), 1), merged(layout.getFragmentFactors(), 1),
      merged(layout.getLocalFactors(), 1), layout.getSew(), layout.getLmulEighths(), layout.getVl(),
      layout.getRegisterGroups(), layout.getValidity());
  auto result = riscv::ValueType::get(builder.getContext(), type.getElementType(),
      merged(type.getShape(), *extent), axes, flat);
  auto coordinates = riscv::RegisterCoordinates::get(layout);
  auto flattened = riscv::RegisterCoordinates::get(flat);
  if (!coordinates || !flattened || *count > 65536 ||
      coordinates->parts() != flattened->parts() || coordinates->lanes() != flattened->lanes())
    return std::nullopt;
  for (int64_t part = 0; part < coordinates->parts(); ++part)
    for (int64_t lane = 0; lane < *lanes; ++lane) {
      auto point = coordinates->logical(part, lane);
      auto projected = flattened->logical(part, lane);
      if (!point || !projected) return std::nullopt;
      int64_t linear = 0, other = 0;
      for (auto [coordinate, extent] : llvm::zip(*point, type.getShape().asArrayRef()))
        linear = linear * extent + coordinate;
      for (auto [coordinate, extent] : llvm::zip(*projected, result.getShape().asArrayRef()))
        other = other * extent + coordinate;
      if (linear != other) return std::nullopt;
    }
  return result;
}

class PlanRISCVMemoryPass
    : public mlir::PassWrapper<PlanRISCVMemoryPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PlanRISCVMemoryPass)
  explicit PlanRISCVMemoryPass(bool value = false) { nestedDomainOnly = value; }
  PlanRISCVMemoryPass(const PlanRISCVMemoryPass &other)
      : PassWrapper(other) { copyOptionValuesFrom(&other); }

  llvm::StringRef getArgument() const override {
    return "weft-riscv-plan-memory";
  }
  llvm::StringRef getDescription() const override {
    return "Select and materialize memory forms from descriptors and value layouts";
  }

  void runOnOperation() override {
    if (mlir::failed(riscv_internal::selectPointerMemory(getOperation()))) {
      signalPassFailure();
      return;
    }
    mlir::Builder builder(&getContext());
    mlir::IRRewriter rewriter(&getContext());
    bool failed = false;
    int64_t nextAxis = 0;
    getOperation().walk([&](mlir::Operation *operation) {
      auto observe = [&](mlir::Type type) {
        for (int64_t axis : riscv_internal::logicalAxes(type))
          nextAxis = std::max(nextAxis, axis + 1);
        if (auto point = mlir::dyn_cast<riscv::PointType>(type))
          nextAxis = std::max(nextAxis, point.getDomain().getAxisId() + 1);
        if (auto domain = mlir::dyn_cast<riscv::DomainType>(type))
          nextAxis = std::max(nextAxis, domain.getAxisId() + 1);
      };
      for (mlir::Type type : operation->getOperandTypes())
        observe(type);
      for (mlir::Type type : operation->getResultTypes())
        observe(type);
    });
    llvm::SmallVector<riscv::ConvertLayoutOp> renamedFieldConversions;
    getOperation().walk([&](riscv::ConvertLayoutOp conversion) {
      renamedFieldConversions.push_back(conversion);
    });
    for (auto conversion : renamedFieldConversions) {
      auto reshape = conversion.getInput().getDefiningOp<riscv::ReshapeOp>();
      if (!reshape || conversion.getConversion().getEffect() != "pure" ||
          conversion->getBlock() != reshape->getBlock() ||
          !llvm::equal(reshape.getOrder(), reshape.getInput().getType().getAxisIds().asArrayRef()) ||
          reshape.getInput().getType().getShape() != conversion.getResult().getType().getShape() ||
          !riscv::fieldReadProjection(reshape.getInput())) continue;
      auto input = reshape.getInput().getType();
      auto selected = conversion.getResult().getType();
      auto layout = selected.getLayout();
      auto mapped = riscv::LayoutAttr::get(&getContext(), layout.getCarrier(), input.getAxisIds(),
          layout.getTimeFactors(), layout.getLaneFactors(), layout.getReplicaFactors(),
          layout.getFragmentFactors(), layout.getLocalFactors(), layout.getSew(),
          layout.getLmulEighths(), layout.getVl(), layout.getRegisterGroups(),
          layout.getValidity(), layout.getReplicaGroup());
      rewriter.setInsertionPoint(reshape);
      auto supply = riscv::ConvertLayoutOp::create(rewriter, reshape.getLoc(),
          riscv_internal::withLayout(input, mapped), reshape.getInput(),
          riscv_internal::layoutConversion(builder, input.getLayout(), mapped),
          riscv::AccessAttr(), riscv_internal::unselectedLeaf(builder));
      riscv_internal::copyOrigin(conversion, supply);
      rewriter.setInsertionPoint(conversion);
      auto renamed = riscv::ReshapeOp::create(rewriter, conversion.getLoc(), selected, supply.getResult(),
                                            input.getAxisIds(), mlir::DenseI64ArrayAttr());
      riscv_internal::copyOrigin(conversion, renamed);
      rewriter.replaceOp(conversion, renamed.getResult());
    }
    // Select a scalar record before considering a complete numeric field
    // snapshot. Its remaining field axes can still have vector consumers.
    // readCrossesWrite above keeps the original saved-value contract.
    projectScalarRecordFields(getOperation(), rewriter);
    if (mlir::failed(riscv_internal::materializeFieldReads(getOperation(), rewriter,
        [&](riscv::FieldOp field, mlir::Type type) { return fieldAccess(builder, field, type); }))) {
      signalPassFailure();
      return;
    }
    // Close field addressing before choosing a carrier for whole-table loads.
    // A complete natural record field may be an indexed descriptor supply;
    // its load need not first fit a multi-axis register carrier.
    getOperation().walk([&](riscv::FieldOp operation) {
      riscv_internal::FieldFacts facts = riscv_internal::fieldFacts(operation);
      if (facts.mapping == "opaque") {
        operation.emitError("encoded field has no complete storage mapping");
        failed = true;
        return;
      }
      auto access = fieldAccess(builder, operation, operation.getResult().getType());
      auto target = operation->getParentOfType<riscv::KernelOp>().getTarget();
      if (access.getForm() == "indexed" && !target.getHasIndexedMemory()) {
        operation.emitError("encoded field requires indexed memory unsupported by the target profile");
        failed = true;
        return;
      }
      operation.setAccessAttr(access);
      operation.setLeafAttr(transferLeaf(
          builder, "encoded-field", ("rvv.encoded." + access.getMapping()).str()));
      if (riscv::isContiguousRecordField(operation.getResult())) {
        llvm::SmallVector<riscv::LoadOp> readers;
        for (auto *user : operation.getResult().getUsers())
          if (auto read = mlir::dyn_cast<riscv::LoadOp>(user)) readers.push_back(read);
        for (auto read : readers) {
          rewriter.setInsertionPoint(read);
          auto zero = mlir::arith::ConstantIndexOp::create(rewriter, read.getLoc(), 0);
          auto view = riscv::FieldViewOp::create(rewriter, read.getLoc(), operation.getResult().getType(),
                                                operation.getResult(), zero);
          riscv_internal::copyOrigin(operation, view);
          read.getRegionMutable().assign(view.getResult());
        }
      }
    });
    if (failed) { signalPassFailure(); return; }
    llvm::SmallVector<riscv::LoadOp> deadTableLoads;
    llvm::SmallVector<riscv::MaterializeOp> deadTableMaterializations;
    llvm::DenseMap<mlir::Value, mlir::Value> tableSnapshots;
    if (!nestedDomainOnly) {
    llvm::SmallVector<riscv::ConvertLayoutOp> localReads;
    getOperation().walk([&](riscv::ConvertLayoutOp conversion) {
      if (conversion.getConversion().getKind() == "local_load" &&
          conversion.getInput().getType().getLayout().getCarrier() == "local" &&
          riscv_internal::hasOwnedLocalStorage(conversion.getInput()))
        localReads.push_back(conversion);
    });
    for (auto conversion : localReads) {
      auto result = conversion.getResult().getType();
      if (!riscv_internal::isCompleteLocalRead(conversion)) continue;
      rewriter.setInsertionPoint(conversion);
      auto view = riscv_internal::localView(rewriter, conversion.getInput(), conversion);
      if (mlir::failed(view)) {
        conversion.emitError("selected local read has no actual storage dimensions");
        failed = true;
        continue;
      }
      auto slice = riscv_internal::completeLocalSlice(rewriter, *view);
      auto access = riscv_internal::denseAccess(builder,
          mlir::cast<riscv::MemDescType>(slice.getType()), result);
      auto load = riscv::LoadOp::create(rewriter, conversion.getLoc(), result, slice,
          mlir::Value(), access, transferLeaf(builder, "load", ("rvv.load." + access.getForm()).str()));
      riscv_internal::copyOrigin(conversion, slice.getDefiningOp());
      riscv_internal::copyOrigin(conversion, load);
      rewriter.replaceOp(conversion, load.getResult());
    }
    getOperation().walk([&](riscv::LoadOp operation) {
      // ReadSnapshots owns the allocated copy and its exact transfer leaf.
      // Replaying memory selection must not turn that copy into a plain load.
      if (operation.getSnapshotStorage())
        return;
      auto memory = operation.getRegion().getType();
      auto encoding = mlir::cast<kernel::EncodingType>(memory.getEncoding());
      auto original = mlir::dyn_cast<riscv::ValueType>(operation.getResult().getType());
      if (encoding.getKind() == "dense" && original) {
        auto parts = riscv_internal::staticProduct(original.getLayout().getTimeFactors().asArrayRef());
        if (parts && *parts > 1 && original.getLayout().getValidity() == "full" &&
            riscv::isAddressableDenseDescriptor(operation.getRegion())) {
          llvm::SmallVector<riscv::LookupOp> indexedConsumers;
          for (mlir::Operation *user : operation.getResult().getUsers())
            if (auto lookup = mlir::dyn_cast<riscv::LookupOp>(user);
                lookup && lookup.getTable() == operation.getResult() &&
                !riscv::readCrossesWrite(operation, lookup))
              indexedConsumers.push_back(lookup);
          // A multi-issue table cannot be one register gather source. Preserve
          // the unchanged read interval as an indexed descriptor edge before
          // trying to repack the unused whole table into a memory carrier.
          for (auto lookup : indexedConsumers)
            lookup.getTableMutable().assign(operation.getRegion());
          if (!indexedConsumers.empty() && operation.getResult().use_empty()) {
            deadTableLoads.push_back(operation);
            return;
          }
        }
        if (auto flat = linearLocalCarrier(operation.getRegion(), original, operation, builder)) {
          rewriter.setInsertionPoint(operation);
          auto descriptor = riscv::MemDescType::get(
              rewriter.getContext(), memory.getEncoding(), flat->getShape(), flat->getAxisIds(),
              linearLocalStrides(builder, *flat),
              rewriter.getDenseI64ArrayAttr(llvm::SmallVector<int64_t>(flat->getShape().size(), 0)),
              memory.getAlignment(), "slice", memory.getAccess(), memory.getAliasSet(),
              memory.getLayoutIdentity(), memory.getStorageBits(), 1, 0);
          auto linear = riscv::LinearViewOp::create(rewriter, operation.getLoc(), descriptor, operation.getRegion());
          // The memory edge and numerical reshape describe the same existing
          // private byte range. No pack, copy, or expanded register tuple.
          auto region = riscv::SliceOp::create(rewriter, operation.getLoc(), descriptor, linear,
              mlir::ValueRange{}, rewriter.getArrayAttr(llvm::SmallVector<mlir::Attribute>(flat->getShape().size(), rewriter.getStringAttr("all"))));
          operation.getRegionMutable().assign(region);
          operation.getResult().setType(*flat);
          rewriter.setInsertionPointAfter(operation);
          auto restored = riscv::ReshapeOp::create(rewriter, operation.getLoc(), original,
              operation.getResult(), flat->getAxisIds(), mlir::DenseI64ArrayAttr());
          riscv_internal::copyOrigin(operation, linear);
          riscv_internal::copyOrigin(operation, region);
          riscv_internal::copyOrigin(operation, restored);
          operation.getResult().replaceAllUsesExcept(restored.getResult(), restored);
          memory = descriptor;
          original = *flat;
        }
        auto carrier = denseMemoryCarrier(operation, original, builder);
        if (mlir::failed(carrier)) { failed = true; return; }
        if (*carrier != original) {
          operation.getResult().setType(*carrier);
          rewriter.setInsertionPointAfter(operation);
          auto conversion = riscv::ConvertLayoutOp::create(rewriter, operation.getLoc(), original,
              operation.getResult(), riscv_internal::conversion(builder, "lane_repack", "pure",
                  riscv::rvvLayoutRepackTemporaryGroups(operation->getParentOfType<riscv::KernelOp>().getTarget(), *carrier, original)),
              riscv::AccessAttr(), riscv_internal::unselectedLeaf(builder));
          riscv_internal::copyOrigin(operation, conversion);
          operation.getResult().replaceAllUsesExcept(conversion.getResult(), conversion);
        }
      }
      llvm::StringRef mapping = encoding.getKind() == "dense" ? "dense" : "opaque";
      auto access = encoding.getKind() == "dense"
                        ? riscv_internal::denseAccess(
                              builder, memory, operation.getResult().getType())
                        : makeAccess(builder, "unit", mapping,
                                     memory.getAlignment());
      if (mlir::failed(verifyAccessCapability(operation, access))) {
        failed = true;
        return;
      }
      llvm::StringRef form = access.getForm();
      operation.setAccessAttr(access);
      operation.setLeafAttr(
          transferLeaf(builder, "load", form == "strided" &&
              preferUnitStrideProbe(operation.getRegion(), operation.getResult().getType())
                  ? "rvv.load.dynamic-stride" : ("rvv.load." + form).str()));
    });
    getOperation().walk([&](riscv::StoreOp operation) {
      if (mlir::failed(riscv_internal::materializeFieldStoreView(rewriter, operation))) {
        failed = true;
        return;
      }
      if (operation.getRegion().getDefiningOp<riscv::FieldOp>()) {
        if (mlir::failed(riscv_internal::planFieldStore(rewriter, operation)))
          failed = true;
        return;
      }
      auto original = mlir::dyn_cast<riscv::ValueType>(operation.getValue().getType());
      auto memoryType = mlir::dyn_cast<riscv::MemDescType>(operation.getRegion().getType());
      if (operation.getRegion().getDefiningOp<riscv::BindViewOp>() && memoryType) {
        rewriter.setInsertionPoint(operation);
        auto slice = riscv::SliceOp::create(rewriter, operation.getLoc(), memoryType,
            operation.getRegion(), mlir::ValueRange{},
            rewriter.getArrayAttr(llvm::SmallVector<mlir::Attribute>(memoryType.getShape().size(),
                rewriter.getStringAttr("all"))));
        riscv_internal::copyOrigin(operation, slice);
        operation.getRegionMutable().assign(slice.getResult());
      }
      if (original && memoryType &&
          mlir::cast<kernel::EncodingType>(memoryType.getEncoding()).getKind() == "dense") {
        if (auto flat = linearLocalCarrier(operation.getRegion(), original, operation, builder)) {
          rewriter.setInsertionPoint(operation);
          auto descriptor = riscv::MemDescType::get(
              rewriter.getContext(), memoryType.getEncoding(), flat->getShape(), flat->getAxisIds(),
              linearLocalStrides(builder, *flat),
              rewriter.getDenseI64ArrayAttr(llvm::SmallVector<int64_t>(flat->getShape().size(), 0)),
              memoryType.getAlignment(), "slice", memoryType.getAccess(), memoryType.getAliasSet(),
              memoryType.getLayoutIdentity(), memoryType.getStorageBits(), 1, 0);
          auto linear = riscv::LinearViewOp::create(rewriter, operation.getLoc(), descriptor, operation.getRegion());
          auto region = riscv::SliceOp::create(rewriter, operation.getLoc(), descriptor, linear,
              mlir::ValueRange{}, rewriter.getArrayAttr(llvm::SmallVector<mlir::Attribute>(flat->getShape().size(), rewriter.getStringAttr("all"))));
          auto flattened = riscv::ReshapeOp::create(rewriter, operation.getLoc(), *flat,
              operation.getValue(), original.getAxisIds(), mlir::DenseI64ArrayAttr());
          riscv_internal::copyOrigin(operation, linear);
          riscv_internal::copyOrigin(operation, region);
          riscv_internal::copyOrigin(operation, flattened);
          operation.getValueMutable().assign(flattened);
          operation.getRegionMutable().assign(region);
          original = *flat;
        }
        auto carrier = denseMemoryCarrier(operation, original, builder);
        if (mlir::failed(carrier)) { failed = true; return; }
        if (*carrier != original) {
          rewriter.setInsertionPoint(operation);
          auto conversion = riscv::ConvertLayoutOp::create(rewriter, operation.getLoc(), *carrier,
              operation.getValue(), riscv_internal::conversion(builder, "lane_repack", "pure",
                  riscv::rvvLayoutRepackTemporaryGroups(operation->getParentOfType<riscv::KernelOp>().getTarget(), original, *carrier)),
              riscv::AccessAttr(), riscv_internal::unselectedLeaf(builder));
          riscv_internal::copyOrigin(operation, conversion);
          operation.getValueMutable().assign(conversion.getResult());
        }
      }
      auto memory = operation.getRegion().getType();
      auto encoding = mlir::cast<kernel::EncodingType>(memory.getEncoding());
      llvm::StringRef mapping = encoding.getKind() == "dense" ? "dense" : "opaque";
      auto access = encoding.getKind() == "dense"
                        ? riscv_internal::denseAccess(
                              builder, memory, operation.getValue().getType())
                        : makeAccess(builder, "unit", mapping,
                                     memory.getAlignment());
      if (mlir::failed(verifyAccessCapability(operation, access))) {
        failed = true;
        return;
      }
      llvm::StringRef form = access.getForm();
      operation.setAccessAttr(access);
      auto value =
          mlir::dyn_cast<riscv::ValueType>(operation.getValue().getType());
      const bool scalar = !value || value.getLayout().getCarrier() == "scalar";
      operation.setLeafAttr(transferLeaf(
          builder, "store",
          scalar ? "scalar.store" : form == "strided" && preferUnitStrideProbe(operation.getRegion(), value)
              ? "rvv.store.dynamic-stride" : ("rvv.store." + form).str()));
    });
    getOperation().walk([&](riscv::ScalarTileLoadOp operation) {
      if (operation.getLeaf().getInstruction() != "scalar.tile-load") return;
      auto type = operation.getResult().getType();
      if (type.getAxisIds().empty()) return;
      int64_t axis = type.getAxisIds().asArrayRef().back();
      if (type.getShape().asArrayRef().back() < 2 ||
          !riscv::isInnermostDenseAxis(operation.getSource(), axis) ||
          !riscv::denseArgumentStride(operation.getSource(), axis)) return;
      llvm::StringRef instruction = riscv::hasUnitStrideProof(operation, operation.getSource(), axis)
          ? "scalar.tile-load.unit" : "scalar.tile-load.dynamic-stride";
      operation.setLeafAttr(riscv_internal::leaf(builder, "transfer", "scalar-tile-load", instruction,
          instruction, 0, 0, 0, 0, "none", "exact", {axis}));
    });
    auto selectTileTransfer = [&](mlir::Operation *operation, mlir::Value memory, riscv::ValueType value, bool store) {
      auto old = operation->getAttrOfType<riscv::LeafAttr>("leaf");
      auto access = operation->getAttrOfType<riscv::AccessAttr>("access");
      if (access.getForm() == "strided")
        for (auto [axis, lanes] : llvm::zip(value.getAxisIds().asArrayRef(), value.getLayout().getLaneFactors().asArrayRef())) {
          if (lanes <= 1 || !riscv::hasUnitStrideProof(operation, memory, axis)) continue;
          access = riscv::AccessAttr::get(builder.getContext(), "unit", access.getMapping(),
              access.getAlignment(), access.getIndexSEW(), access.getSegmentFields(), access.getGroupSize(),
              access.getLayerSize(), access.getJoinFields(), access.getJoinLowBits(), access.getJoinRole(),
              access.getBitOffset(), access.getStorageBits(), access.getOrder(), access.getFieldChunkBytes());
          operation->setAttr("access", access);
        }
      bool dynamic = access.getForm() == "strided" && preferUnitStrideProbe(memory, value);
      std::string instruction = store ? "rvv.tile-store" : "rvv.tile-load";
      if (riscv::tileIsCompleteMemory(operation->getParentOfType<riscv::KernelOp>().getTarget(),
                                      memory, value)) instruction += ".full";
      if (dynamic) instruction += ".dynamic-stride";
      operation->setAttr("leaf", riscv_internal::leaf(builder, old.getEngine(), old.getFamily(),
          instruction, instruction, old.getOperandGroups(), old.getResultGroups(), old.getTemporaryGroups(),
          old.getFragmentGroups(), old.getMask(), old.getTail(), old.getParameters().asArrayRef(), old.getLocalBytes()));
    };
    getOperation().walk([&](riscv::RVVTileLoadOp operation) {
      if (!operation.getLeaf().getInstruction().starts_with("rvv.tile-load.segment"))
        selectTileTransfer(operation, operation.getSource(), operation.getResult().getType(), false);
    });
    getOperation().walk([&](riscv::RVVTileStoreOp operation) {
      if (operation.getLeaf().getInstruction() != "rvv.tile-store.segment" &&
          operation.getLeaf().getInstruction() != "rvv.tile-store.segment.full")
        selectTileTransfer(operation, operation.getDestination(), operation.getInput().getType(), true);
    });
    getOperation().walk([&](riscv::LookupOp operation) {
      auto field = operation.getTable().getDefiningOp<riscv::FieldOp>();
      if (!field) return;
      auto type = mlir::dyn_cast<riscv::ValueType>(field.getResult().getType());
      auto facts = riscv_internal::fieldFacts(field);
      if (operation.getBounds() != "in_bounds" || !type || type.getShape().size() != 1 ||
          facts.mapping != "natural" || facts.logicalRank != 1 ||
          riscv_internal::logicalBitWidth(type) != 8 || facts.bitOffset % 8 != 0)
        return;
      // A bounded numerical lookup still names the admitted field. Keep
      // that Encoding relation for the normal projected transfer selector,
      // rather than snapshotting every byte to serve one small window.
      // The original encoded read remains the snapshot/alias authority.
      rewriter.setInsertionPoint(operation);
      auto projection = riscv::ExtractOp::create(rewriter, operation.getLoc(),
          operation.getResult().getType(), field.getResult(),
          mlir::ValueRange{operation.getIndices()},
          rewriter.getArrayAttr({rewriter.getStringAttr("gather")}),
          riscv_internal::unassignedAccess(rewriter),
          riscv_internal::unselectedLeaf(rewriter));
      riscv_internal::copyOrigin(operation, projection);
      rewriter.replaceOp(operation, projection.getResult());
    });

    // Register gathers must see a numeric table, with its storage decode
    // already explicit, before selecting and narrowing their index carriers.
    riscv_internal::materializeWholeLayeredReads(getOperation());
    // A rank-one field gather can be a static storage window even when a
    // positional local tile gave its output a different coordinate identity.
    // Freeze the proven window on the field's own axis, then retain the
    // author's result identity on an explicit reshape edge. Later value
    // materialization must not turn its eliminated address expression into a
    // numerical scratch array.
    llvm::SmallVector<riscv::ExtractOp> fieldWindows;
    getOperation().walk([&](riscv::ExtractOp op) { fieldWindows.push_back(op); });
    for (auto op : fieldWindows) {
      auto input = op.getInput().getType();
      auto output = mlir::dyn_cast<riscv::ValueType>(op.getResult().getType());
      auto field = op.getInput().getDefiningOp<riscv::FieldOp>();
      if (!field || !output || input.getShape().size() != 1 || output.getShape().size() != 1 ||
          input.getAxisIds() == output.getAxisIds() ||
          output.getLayout().getCarrier() != "rvv" || output.getLayout().getValidity() != "full" ||
          op.getSelectors().size() != 1 || op.getIndices().size() != 1 ||
          mlir::cast<mlir::StringAttr>(op.getSelectors()[0]).getValue() != "gather") continue;
      auto relation = riscv_internal::analyzeRegularIndexRelation(op.getIndices()[0]);
      const int64_t count = output.getShape()[0], extent = input.getShape()[0];
      auto indexType = mlir::cast<riscv::ValueType>(op.getIndices()[0].getType());
      auto indexElement = mlir::dyn_cast<mlir::IntegerType>(indexType.getElementType());
      if (!relation || relation->dynamicBase || relation->base < 0 || count <= 0 ||
          extent < count || relation->stride != 1 || relation->repeat != 1 || relation->base > extent - count ||
          !indexElement || !indexElement.isUnsigned() || indexElement.getWidth() > 64 ||
          static_cast<__int128>(relation->base) + count > (static_cast<__int128>(1) << indexElement.getWidth()))
        continue;
      auto layout = output.getLayout();
      auto renamedLayout = riscv::LayoutAttr::get(builder.getContext(), layout.getCarrier(), input.getAxisIds(),
          layout.getTimeFactors(), layout.getLaneFactors(), layout.getReplicaFactors(),
          layout.getFragmentFactors(), layout.getLocalFactors(), layout.getSew(), layout.getLmulEighths(),
          layout.getVl(), layout.getRegisterGroups(), layout.getValidity());
      auto renamedType = riscv::ValueType::get(builder.getContext(), output.getElementType(),
          output.getShape(), input.getAxisIds(), renamedLayout);
      rewriter.setInsertionPoint(op);
      auto indexLayout = indexType.getLayout();
      auto selectedIndexLayout = riscv::LayoutAttr::get(builder.getContext(), indexLayout.getCarrier(), input.getAxisIds(),
          indexLayout.getTimeFactors(), indexLayout.getLaneFactors(), indexLayout.getReplicaFactors(),
          indexLayout.getFragmentFactors(), indexLayout.getLocalFactors(), indexLayout.getSew(), indexLayout.getLmulEighths(),
          indexLayout.getVl(), indexLayout.getRegisterGroups(), indexLayout.getValidity());
      auto selectedIndexType = riscv::ValueType::get(builder.getContext(), indexType.getElementType(),
          indexType.getShape(), input.getAxisIds(), selectedIndexLayout);
      auto selectedIndex = riscv::IotaOp::create(rewriter, op.getLoc(), selectedIndexType,
          relation->base, relation->base + count, riscv_internal::unselectedLeaf(builder));
      auto selected = riscv::ExtractOp::create(rewriter, op.getLoc(), renamedType, op.getInput(),
          mlir::ValueRange{selectedIndex}, builder.getArrayAttr({builder.getStringAttr("gather")}), op.getAccess(),
          riscv_internal::unselectedLeaf(builder));
      auto renamed = riscv::ReshapeOp::create(rewriter, op.getLoc(), output, selected,
          input.getAxisIds(), mlir::DenseI64ArrayAttr());
      riscv_internal::copyOrigin(op, selected);
      riscv_internal::copyOrigin(op, renamed);
      auto index = op.getIndices()[0];
      rewriter.replaceOp(op, renamed.getResult());
      llvm::DenseSet<mlir::Operation *> visited;
      eraseDeadRegularIndexChain(index, visited, rewriter);
    }
    // A statically contiguous register window is a subgroup projection. Keep
    // the gather's axis rename explicit, but do not build a full-width index
    // vector or keep the entire table live for each narrow consumer.
    llvm::SmallVector<riscv::ExtractOp> registerWindows;
    getOperation().walk([&](riscv::ExtractOp op) { registerWindows.push_back(op); });
    mlir::IRRewriter sliceRewriter(builder.getContext());
    for (auto op : registerWindows) {
      auto input = op.getInput().getType();
      auto output = mlir::dyn_cast<riscv::ValueType>(op.getResult().getType());
      if (!output || riscv_internal::sourceField(op.getInput()) ||
          input.getShape().size() != 1 || output.getShape().size() != 1 ||
          op.getIndices().size() != 1 || op.getSelectors().size() != 1 ||
          mlir::cast<mlir::StringAttr>(op.getSelectors()[0]).getValue() != "gather" ||
          input.getElementType() != output.getElementType()) continue;
      auto from = input.getLayout(), to = output.getLayout();
      const int64_t count = output.getShape()[0], total = input.getShape()[0];
      if (from.getCarrier() != "rvv" || to.getCarrier() != "rvv" ||
          from.getValidity() != "full" || to.getValidity() != "full" ||
          count <= 0 || total < count || total != from.getVl() ||
          from.getLaneFactors()[0] != total || from.getTimeFactors()[0] != 1 ||
          from.getReplicaFactors()[0] != 1 || from.getFragmentFactors()[0] != 1 ||
          from.getLocalFactors()[0] != 1 || to.getLaneFactors()[0] != count ||
          to.getTimeFactors()[0] != 1 || to.getReplicaFactors()[0] != 1 ||
          to.getFragmentFactors()[0] != 1 || to.getLocalFactors()[0] != 1) continue;
      auto relation = riscv_internal::analyzeRegularIndexRelation(op.getIndices()[0]);
      if (!relation || relation->dynamicBase || relation->stride != 1 || relation->repeat != 1 ||
          relation->base < 0 || relation->base > total - count || relation->base % count) continue;
      auto target = op->getParentOfType<riscv::KernelOp>().getTarget();
      const int64_t bits = riscv_internal::logicalBitWidth(input.getElementType());
      if (count * bits * 8 % target.getVlenBits()) continue;
      const int64_t width = count * bits * 8 / target.getVlenBits();
      if (width < 8 || width > from.getLmulEighths() ||
          !llvm::is_contained(target.getLegalLMULEighths().asArrayRef(), width)) continue;
      auto one = builder.getDenseI64ArrayAttr({1});
      auto lanes = builder.getDenseI64ArrayAttr({count});
      auto sliceLayout = riscv::LayoutAttr::get(builder.getContext(), "rvv", input.getAxisIds(),
          one, lanes, one, one, one, bits, width, count, (width + 7) / 8, "full");
      auto sliceType = riscv::ValueType::get(builder.getContext(), input.getElementType(),
          output.getShape(), input.getAxisIds(), sliceLayout);
      const int64_t offsets[] = {relation->base};
      if (!riscv::supportsRVVRegisterSlice(target, input, sliceType, offsets)) continue;
      sliceRewriter.setInsertionPoint(op);
      auto sliced = riscv::RVVIssueSliceOp::create(sliceRewriter, op.getLoc(), sliceType,
          op.getInput(), builder.getDenseI64ArrayAttr({0}), builder.getDenseI64ArrayAttr(offsets),
          riscv_internal::leaf(builder, "transfer", "issue-slice", "rvv.issue-slice.split",
              "rvv.issue-slice.split", 0, 0, 0, 0, "none", "exact"));
      auto resultLayout = riscv::LayoutAttr::get(builder.getContext(), "rvv", output.getAxisIds(),
          one, lanes, one, one, one, bits, width, count, (width + 7) / 8, "full");
      auto resultType = riscv::ValueType::get(builder.getContext(), output.getElementType(),
          output.getShape(), output.getAxisIds(), resultLayout);
      auto renamed = riscv::ReshapeOp::create(sliceRewriter, op.getLoc(), resultType, sliced,
          input.getAxisIds(), mlir::DenseI64ArrayAttr());
      riscv_internal::copyOrigin(op, sliced);
      riscv_internal::copyOrigin(op, renamed);
      llvm::SmallVector<riscv::ConvertLayoutOp> narrowUses;
      for (auto *user : op.getResult().getUsers())
        if (auto conversion = mlir::dyn_cast<riscv::ConvertLayoutOp>(user);
            conversion && conversion.getResult().getType() == resultType)
          narrowUses.push_back(conversion);
      for (auto conversion : narrowUses) sliceRewriter.replaceOp(conversion, renamed.getResult());
      if (op.getResult().use_empty()) sliceRewriter.eraseOp(op);
      else if (resultType == output) sliceRewriter.replaceOp(op, renamed.getResult());
      else {
        auto expanded = riscv::ConvertLayoutOp::create(sliceRewriter, op.getLoc(), output, renamed,
            riscv_internal::layoutConversion(builder, resultLayout, to), riscv::AccessAttr(),
            riscv_internal::unselectedLeaf(builder));
        riscv_internal::copyOrigin(op, expanded);
        sliceRewriter.replaceOp(op, expanded.getResult());
      }
    }
    getOperation().walk([&](riscv::FieldReadOp read) {
      auto field = riscv::fieldReadProjection(read.getInput());
      if (!field)
        return;
      auto access = fieldAccess(builder, field, read.getResult().getType());
      if (!riscv::isContiguousInterleavedScalarRead(read.getInput(), read.getResult().getType(), access))
        return;
      auto temporary = riscv::fieldReadTemporaryGroups(read.getInput(), read.getResult().getType(), access, read.getIndices());
      if (!temporary) {
        read.emitError("contiguous interleaved field read has no closed resource contract");
        failed = true;
        return;
      }
      auto instruction = riscv::fieldReadInstruction(read.getInput(), read.getResult().getType(), access);
      read.setAccessAttr(access);
      read.setLeafAttr(riscv_internal::leaf(builder, "transfer", "field-read", instruction, instruction,
          0, 0, *temporary, 0, "none", "exact"));
    });
    }
    auto planExtractAccess = [&](riscv::ExtractOp operation, bool finalizeIndexed) {
      auto regular = operation->getAttrOfType<mlir::DenseI64ArrayAttr>("index_pattern");
      if (regular && operation.getAccess().getForm() == "register") {
        auto result = mlir::dyn_cast<riscv::ValueType>(operation.getResult().getType());
        auto indices = riscv::rvvRegularGatherIndices(operation.getInput().getType(), result,
                                                      regular.asArrayRef());
        if (!indices) {
          operation.emitError("regular register gather lost its uniform carrier mapping");
          failed = true;
          return;
        }
        operation.setLeafAttr(riscv_internal::leaf(builder, "rvv", "extract",
            "rvv.extract.regular-scalar", "rvv.extract.regular-scalar", 0, 0,
            0, 0, "none", "exact", *indices));
        return;
      }
      if (auto parts = riscv::scalarExtractParts(operation)) {
        operation.setAccessAttr(makeAccess(builder, "register", "natural", 1));
        operation.setLeafAttr(riscv_internal::leaf(builder, "scalar", "extract",
            "scalar.replica-project", "scalar.replica-project", 0, 0, 0, 0, "none", "exact", *parts));
        return;
      }
      if (auto lanes = riscv::scalarRegisterExtractLanes(operation)) {
        auto groups = operation.getInput().getType().getLayout().getRegisterGroups();
        operation.setAccessAttr(makeAccess(builder, "register", "natural", 1));
        operation.setLeafAttr(riscv_internal::leaf(builder, "rvv", "extract",
            "rvv.extract.scalar", "rvv.extract.scalar", groups, 0, groups, 0,
            "none", "exact", {*lanes}));
        return;
      }
      riscv::AccessAttr access;
      auto field = riscv_internal::sourceField(operation.getInput());
      auto inputLayout = riscv_internal::layoutOf(operation.getInput().getType());
      const bool gather = llvm::any_of(
          operation.getSelectors(), [](mlir::Attribute selector) {
            llvm::StringRef value =
                mlir::cast<mlir::StringAttr>(selector).getValue();
            return value == "gather" || value == "regular";
          });
      mlir::Value gatherIndex;
      size_t gatherCursor = 0;
      for (mlir::Attribute selectorAttribute : operation.getSelectors()) {
        llvm::StringRef selector =
            mlir::cast<mlir::StringAttr>(selectorAttribute).getValue();
        if (selector == "all")
          continue;
        if (gatherCursor >= operation.getIndices().size())
          break;
        if (selector == "gather")
          gatherIndex = operation.getIndices()[gatherCursor];
        ++gatherCursor;
      }
      auto inputValue =
          mlir::dyn_cast<riscv::ValueType>(operation.getInput().getType());
      auto resultValue =
          mlir::dyn_cast<riscv::ValueType>(operation.getResult().getType());
      auto indexValue =
          gatherIndex ? mlir::dyn_cast<riscv::ValueType>(gatherIndex.getType())
                      : riscv::ValueType();
      auto inputTime = inputLayout
                           ? riscv_internal::staticProduct(
                                 inputLayout.getTimeFactors().asArrayRef())
                           : std::optional<int64_t>();
      auto inputReplicas =
          inputLayout
              ? riscv_internal::staticProduct(
                    inputLayout.getReplicaFactors().asArrayRef())
              : std::optional<int64_t>();
      const bool completeRegisterSource =
          inputValue && resultValue && indexValue && inputLayout &&
          inputLayout.getCarrier() == "rvv" &&
          resultValue.getLayout().getCarrier() == "rvv" &&
          indexValue.getLayout().getCarrier() == "rvv" &&
          inputTime && *inputTime == 1 && inputReplicas && *inputReplicas == 1;
      // Register gather indices use the data SEW. Narrow only after proving
      // that every logical index is in the complete table; the original index
      // SSA value and all of its other consumers retain their declared type.
      // An encoded projection is not yet a numeric table. Only byte-addressed
      // natural fields have a complete-table read here; joined/layered fields
      // keep their selected indexed decode rather than inventing a table read.
      if (completeRegisterSource && operation.getSelectors().size() == 1 &&
          operation.getIndices().size() == 1 && inputValue.getShape().size() == 1 &&
          (!field || (field.getAccess().getMapping() == "natural" &&
                      riscv_internal::logicalBitWidth(inputValue.getElementType()) % 8 == 0)) &&
          inputLayout.getSew() == resultValue.getLayout().getSew() &&
          inputLayout.getLmulEighths() == resultValue.getLayout().getLmulEighths() &&
          indexValue.getLayout().getSew() > resultValue.getLayout().getSew()) {
        auto range = riscv_internal::integerRange(gatherIndex);
        const int64_t bits = resultValue.getLayout().getSew();
        if (range && bits > 0 && bits < 63 && range->minimum >= 0 &&
            range->maximum < inputValue.getShape()[0] &&
            range->maximum < (int64_t{1} << bits)) {
          auto element = mlir::IntegerType::get(builder.getContext(), bits,
                                                mlir::IntegerType::Unsigned);
          auto narrowType = riscv::ValueType::get(builder.getContext(), element,
              indexValue.getShape(), indexValue.getAxisIds(), indexValue.getLayout());
          auto target = operation->getParentOfType<riscv::KernelOp>().getTarget();
          auto layout = riscv_internal::projectLayout(builder, narrowType,
                                                       indexValue.getLayout(), target);
          auto narrowValue = layout ? mlir::cast<riscv::ValueType>(
              riscv_internal::withLayout(narrowType, layout)) : riscv::ValueType();
          auto suppliedIndex = riscv::ValueType::get(builder.getContext(), element,
              indexValue.getShape(), indexValue.getAxisIds(), resultValue.getLayout());
          if (narrowValue &&
              riscv::hasContiguousRVVTimeRepartition(narrowValue, suppliedIndex) &&
              indexValue.getShape() == resultValue.getShape() &&
              indexValue.getAxisIds() == resultValue.getAxisIds()) {
            llvm::SmallVector<riscv::ValueType> steps;
            for (int64_t stepBits = indexValue.getLayout().getSew() / 2;
                 stepBits >= bits; stepBits /= 2) {
              auto stepElement = mlir::IntegerType::get(builder.getContext(), stepBits,
                                                        mlir::IntegerType::Unsigned);
              auto stepType = riscv::ValueType::get(builder.getContext(), stepElement,
                  indexValue.getShape(), indexValue.getAxisIds(), indexValue.getLayout());
              auto stepLayout = riscv_internal::projectLayout(builder, stepType,
                                                               indexValue.getLayout(), target);
              const int64_t numerator =
                  indexValue.getLayout().getLmulEighths() * stepBits;
              const int64_t sourceBits = indexValue.getLayout().getSew();
              auto replicas = stepLayout ? riscv_internal::staticProduct(
                  stepLayout.getReplicaFactors().asArrayRef()) : std::optional<int64_t>();
              if (!stepLayout || numerator % sourceBits || !replicas) {
                steps.clear();
                break;
              }
              const int64_t stepWidth = numerator / sourceBits;
              stepLayout = riscv::LayoutAttr::get(builder.getContext(), "rvv",
                  stepLayout.getAxisIds(), stepLayout.getTimeFactors(),
                  stepLayout.getLaneFactors(), stepLayout.getReplicaFactors(),
                  stepLayout.getFragmentFactors(), stepLayout.getLocalFactors(),
                  stepBits, stepWidth, stepLayout.getVl(),
                  ((stepWidth + 7) / 8) * *replicas, stepLayout.getValidity(),
                  stepLayout.getReplicaGroup());
              if (!stepLayout || !riscv::supportsRVVLayout(target, stepLayout)) {
                steps.clear();
                break;
              }
              steps.push_back(mlir::cast<riscv::ValueType>(
                  riscv_internal::withLayout(stepType, stepLayout)));
            }
            mlir::IRRewriter rewriter(builder.getContext());
            rewriter.setInsertionPoint(operation);
            for (auto stepType : steps) {
              auto narrowed = riscv::NarrowOp::create(rewriter, operation.getLoc(),
                  stepType, gatherIndex, "rtz", false,
                  riscv_internal::unselectedLeaf(builder));
              riscv_internal::copyOrigin(operation, narrowed);
              gatherIndex = narrowed;
              indexValue = stepType;
            }
            if (indexValue.getElementType() == element &&
                indexValue.getLayout() != suppliedIndex.getLayout()) {
              auto conversion = riscv::ConvertLayoutOp::create(rewriter,
                  operation.getLoc(), suppliedIndex, gatherIndex,
                  riscv_internal::layoutConversion(builder,
                      indexValue.getLayout(), suppliedIndex.getLayout()),
                  riscv::AccessAttr(), riscv_internal::unselectedLeaf(builder));
              riscv_internal::copyOrigin(operation, conversion);
              gatherIndex = conversion;
              indexValue = suppliedIndex;
            }
            operation.getIndicesMutable().assign(gatherIndex);
          }
        }
      }
      const bool compatibleRegisterGather =
          completeRegisterSource &&
          inputLayout.getSew() == resultValue.getLayout().getSew() &&
          inputLayout.getLmulEighths() ==
              resultValue.getLayout().getLmulEighths() &&
          indexValue.getLayout().getSew() == resultValue.getLayout().getSew() &&
          indexValue.getLayout().getLmulEighths() ==
              resultValue.getLayout().getLmulEighths();
      if (gatherIndex) {
        auto scalarPlan = planScalarReplicaGather(operation, gatherIndex);
        if (scalarPlan) {
          operation.setAccessAttr(
              makeAccess(builder, "register", "natural", 1));
          operation.setLeafAttr(riscv_internal::leaf(
              builder, "scalar", "extract", "scalar.replica-gather",
              "scalar.replica-gather", 0, 0));
          operation->setAttr("replica_gather_arity",
                             builder.getI64IntegerAttr(scalarPlan->arity));
          operation->setAttr(
              "replica_gather_candidates",
              builder.getDenseI64ArrayAttr(scalarPlan->candidates));
          operation->setAttr(
              "replica_gather_keys",
              builder.getDenseI64ArrayAttr(scalarPlan->keys));
          return;
        }
        auto vectorPlan = planVectorReplicaGather(operation, gatherIndex);
        if (vectorPlan) {
          operation.setAccessAttr(
              makeAccess(builder, "register", "natural", 1));
          operation.setLeafAttr(riscv_internal::leaf(
              builder, "rvv", "extract", "rvv.extract.lane-to-replica",
              "rvv.extract.lane-to-replica", 1, 0));
          operation->setAttr(
              "lane_gather_count",
              builder.getI64IntegerAttr(vectorPlan->laneCount));
          operation->setAttr(
              "lane_gather_source_parts",
              builder.getDenseI64ArrayAttr(vectorPlan->sourceParts));
          operation->setAttr(
              "lane_gather_index_parts",
              builder.getDenseI64ArrayAttr(vectorPlan->indexParts));
          return;
        }
      }
      if (gather && compatibleRegisterGather) {
        operation.setAccessAttr(makeAccess(builder, "register", "natural", 1));
        auto relation = riscv_internal::analyzeRegularIndexRelation(gatherIndex);
        if (relation && operation.getSelectors().size() == 1 &&
            operation.getIndices().size() == 1 &&
            (!relation->dynamicBase ||
             relation->dynamicBase.getType() == riscv_internal::logicalElement(gatherIndex.getType()))) {
          const int64_t pattern[] = {relation->base, relation->stride, relation->repeat};
          auto indices = riscv::rvvRegularGatherIndices(inputValue, resultValue, pattern);
          if (indices) {
            operation.getIndicesMutable().assign(relation->dynamicBase
                ? mlir::ValueRange{relation->dynamicBase} : mlir::ValueRange{});
            operation.setSelectorsAttr(builder.getArrayAttr({builder.getStringAttr("regular")}));
            operation->setAttr("index_pattern", builder.getDenseI64ArrayAttr(pattern));
            operation.setLeafAttr(riscv_internal::leaf(builder, "rvv", "extract",
                "rvv.extract.regular-scalar", "rvv.extract.regular-scalar", 0, 0,
                0, 0, "none", "exact", *indices));
            return;
          }
        }
        operation.setLeafAttr(riscv_internal::leaf(
            builder, "rvv", "extract", "rvv.extract.vrgather",
            "rvv.extract.vrgather", 0, 0));
        return;
      }
      if (indexValue && resultValue && indexValue.getLayout().getCarrier() == "rvv" &&
          resultValue.getLayout().getCarrier() == "rvv" &&
          !riscv::hasLegalRVVIndexedEMUL(indexValue, resultValue)) {
        // A logical gather can still be a contiguous field window. Its index
        // expression is then eliminated, so index EEW must not constrain the
        // data layout before unit/entry access selection has run.
        if (!finalizeIndexed) {
          operation.setLeafAttr(riscv_internal::unselectedLeaf(builder));
          return;
        }
        // The index can broadcast over free axes, but those axes cannot enlarge
        // the indexed load's data LMUL without enlarging its index EMUL too.
        // Read in the index coordinate domain and represent the consumer's
        // coalesced carrier on a separate, ordinary layout-conversion edge.
        auto target = operation->getParentOfType<riscv::KernelOp>().getTarget();
        auto layout = riscv_internal::projectLayout(builder, resultValue,
                                                     indexValue.getLayout(), target);
        auto supplied = layout ? mlir::cast<riscv::ValueType>(
            riscv_internal::withLayout(resultValue, layout)) : riscv::ValueType();
        if (!supplied || !riscv::hasLegalRVVIndexedEMUL(indexValue, supplied)) {
          operation.emitError("indexed gather has no legal data carrier for its index EEW and domain");
          failed = true;
          return;
        }
        rewriter.setInsertionPointAfter(operation);
        operation.getResult().setType(supplied);
        auto conversion = riscv::ConvertLayoutOp::create(rewriter, operation.getLoc(),
            resultValue, operation.getResult(),
            riscv_internal::layoutConversion(builder, layout, resultValue.getLayout()),
            riscv::AccessAttr(), riscv_internal::unselectedLeaf(builder));
        riscv_internal::copyOrigin(operation, conversion);
        operation.getResult().replaceAllUsesExcept(conversion.getResult(), conversion);
        resultValue = supplied;
      }
      // Encoded fields use the local carrier because their bytes are not yet a
      // numerical register value.  They nevertheless retain an encoded memory
      // edge selected on FieldOp; do not misclassify that representation as a
      // compiler-created local array.
      if (!field && inputLayout && inputLayout.getCarrier() == "local") {
        const bool scalarResult = !resultValue ||
            resultValue.getLayout().getCarrier() == "scalar";
        if (scalarResult) {
          operation.setAccessAttr(makeAccess(builder, "local", "dense", 1));
          operation.setLeafAttr(transferLeaf(builder, "local-extract", "local.extract"));
        } else if (riscv_internal::isLocalDenseRowExtract(operation)) {
          operation.setAccessAttr(makeAccess(builder, "unit", "dense", 1));
          operation.setLeafAttr(riscv_internal::leaf(
              builder, "rvv", "local-dense-read", "rvv.local-dense-read",
              "rvv.local-dense-read", 0, 0));
        } else if (gather) {
          auto temporaries = riscv_internal::localGatherTemporaryGroups(operation);
          if (!temporaries) {
            operation.setLeafAttr(riscv_internal::unselectedLeaf(builder));
            return;
          }
          operation.setAccessAttr(makeAccess(builder, "indexed", "dense", 1));
          auto target =
              operation->getParentOfType<riscv::KernelOp>().getTarget();
          if (!target.getHasIndexedMemory()) {
            operation.emitError(
                "local vector gather is unsupported by the target profile");
            failed = true;
            return;
          }
          operation.setLeafAttr(riscv_internal::leaf(
              builder, "rvv", "local-gather", "rvv.local-gather",
              "rvv.local-gather", 0, 0, *temporaries));
        } else {
          operation.setAccessAttr(makeAccess(builder, "local", "dense", 1));
          operation.setLeafAttr(transferLeaf(builder, "local-extract",
                                             "local.extract"));
        }
        return;
      }
      if (field)
        access = fieldAccess(builder, field, operation.getResult().getType());
      else
        access = makeAccess(builder, "unit", "dense", 1);
      llvm::StringRef form = access.getForm();
      // A shaped gather selector is a real indexed access irrespective of the
      // producer's storage mapping.
      if (llvm::any_of(operation.getSelectors(), [](mlir::Attribute selector) {
            llvm::StringRef value =
                mlir::cast<mlir::StringAttr>(selector).getValue();
            return value == "gather" || value == "regular";
          }))
        form = "indexed";
      if (field && laneTraversesRecords(field, operation.getResult().getType()))
        form = "strided";
      access = makeAccess(builder, form, access.getMapping(),
                          access.getAlignment(), access.getGroupSize(),
                          access.getLayerSize(), access.getJoinFields(),
                          access.getJoinLowBits(), access.getJoinRole(),
                          access.getBitOffset(), access.getStorageBits(),
                          access.getOrder(), access.getFieldChunkBytes());
      if (mlir::failed(verifyAccessCapability(operation, access))) {
        failed = true;
        return;
      }
      operation.setAccessAttr(access);
      operation.setLeafAttr(transferLeaf(
          builder, "extract", ("rvv.extract." + form).str()));
    };
    if (!nestedDomainOnly) {
    getOperation().walk([&](riscv::ExtractOp operation) {
      planExtractAccess(operation, false);
    });

    // A direct logical-u1 field may already carry the complete logical axis;
    // unlike the gather form below, there is no separate projected index from
    // which to recover a window.  The grouped/layered encoding nevertheless
    // defines one exact byte-mask window.  Materialize that physical access
    // before the generic layout conversion so emission never has to recover
    // packed storage geometry from a vector value.
    llvm::SmallVector<riscv::FieldOp> directRVVBitmaskFields;
    getOperation().walk([&](riscv::FieldOp field) {
      auto type = mlir::dyn_cast<riscv::ValueType>(field.getResult().getType());
      auto element = type ? mlir::dyn_cast<mlir::IntegerType>(type.getElementType())
                          : mlir::IntegerType();
      const auto facts = riscv_internal::fieldFacts(field);
      if (!type || !element || element.isSigned() || element.getWidth() != 1 ||
          type.getLayout().getCarrier() != "rvv" ||
          facts.mapping != "grouped_layered" || facts.group <= 0 ||
          facts.layer <= 0 || facts.group != facts.layer * 8 ||
          facts.order != "lo_first" || facts.bitOffset % 8 ||
          (bitmaskWindowAccessForm(field) == "strided" && facts.chunkBytes != 1))
        return;
      directRVVBitmaskFields.push_back(field);
    });
    for (riscv::FieldOp field : directRVVBitmaskFields) {
      auto origType = mlir::cast<riscv::ValueType>(field.getResult().getType());
      auto shape = origType.getShape().asArrayRef();
      llvm::SmallVector<int64_t> ones(shape.size(), 1);
      llvm::SmallVector<int64_t> localFactors(shape.begin(), shape.end());
      auto localLayout = riscv::LayoutAttr::get(
          builder.getContext(), "local", origType.getAxisIds(),
          riscv_internal::integers(builder, ones),
          riscv_internal::integers(builder, ones),
          riscv_internal::integers(builder, ones),
          riscv_internal::integers(builder, ones),
          riscv_internal::integers(builder, localFactors),
          8, 0, 1, 0, "full");
      field.getResult().setType(riscv_internal::withLayout(origType, localLayout));
      llvm::SmallVector<mlir::OpOperand *> directUses;
      for (mlir::OpOperand &use : field.getResult().getUses()) {
        if (!mlir::isa<riscv::FieldReadOp, riscv::ConvertLayoutOp,
                       riscv::ExtractOp, riscv::RVVBitmaskWindowLoadOp>(
                use.getOwner()))
          directUses.push_back(&use);
      }
      if (!directUses.empty()) {
        rewriter.setInsertionPointAfter(field);
        auto bridge = riscv::ConvertLayoutOp::create(
            rewriter, field.getLoc(), origType, field.getResult(),
            riscv_internal::layoutConversion(rewriter, localLayout,
                                             origType.getLayout()),
            riscv::AccessAttr(), riscv_internal::unselectedLeaf(rewriter));
        riscv_internal::copyOrigin(field, bridge);
        for (mlir::OpOperand *use : directUses)
          use->set(bridge.getResult());
      }
    }

    llvm::SmallVector<mlir::Operation *> directBitmaskTransfers;
    getOperation().walk([&](mlir::Operation *operation) {
      if (mlir::isa<riscv::ConvertLayoutOp, riscv::FieldReadOp>(operation))
        directBitmaskTransfers.push_back(operation);
    });
    for (mlir::Operation *conversion : directBitmaskTransfers) {
      auto layout = mlir::dyn_cast<riscv::ConvertLayoutOp>(conversion);
      auto read = mlir::dyn_cast<riscv::FieldReadOp>(conversion);
      if ((layout && layout.getConversion().getEffect() != "pure" &&
           (layout.getConversion().getKind() != "local_load" ||
            layout.getConversion().getEffect() != "read")) ||
          (read && !read.getIndices().empty()))
        continue;
      auto field = conversion->getOperand(0).getDefiningOp<riscv::FieldOp>();
      auto source = field ? mlir::dyn_cast<riscv::ValueType>(field.getResult().getType())
                          : riscv::ValueType();
      auto result = mlir::dyn_cast<riscv::ValueType>(conversion->getResult(0).getType());
      auto sourceElement = source
                               ? mlir::dyn_cast<mlir::IntegerType>(
                                     source.getElementType())
                               : mlir::IntegerType();
      auto resultElement = result
                               ? mlir::dyn_cast<mlir::IntegerType>(
                                     result.getElementType())
                               : mlir::IntegerType();
      const auto facts = field ? riscv_internal::fieldFacts(field)
                               : riscv_internal::FieldFacts();
      if (!field || !source || !result || !sourceElement ||
          sourceElement.isSigned() || sourceElement.getWidth() != 1 ||
          !resultElement || resultElement.isSigned() ||
          resultElement.getWidth() != 1 ||
          (source.getLayout().getCarrier() != "local" &&
           source.getLayout().getCarrier() != "scalar") ||
          result.getLayout().getCarrier() != "rvv" ||
          source.getShape() != result.getShape() ||
          source.getAxisIds() != result.getAxisIds() ||
          facts.mapping != "grouped_layered" || facts.group <= 0 ||
          facts.layer <= 0 || facts.group != facts.layer * 8 ||
          facts.order != "lo_first" || facts.bitOffset % 8 ||
          (bitmaskWindowAccessForm(field) == "strided" && facts.chunkBytes != 1))
        continue;

      std::optional<size_t> windowPosition;
      for (size_t position = 0; position < result.getShape().size(); ++position) {
        const int64_t extent = result.getShape()[position];
        const int64_t time = result.getLayout().getTimeFactors()[position];
        const int64_t lane = result.getLayout().getLaneFactors()[position];
        const int64_t replica = result.getLayout().getReplicaFactors()[position];
        const bool window = extent > 1 && time > 0 && lane > 0 && replica > 0 &&
                            time * lane * replica == extent &&
                            result.getLayout().getFragmentFactors()[position] == 1 &&
                            result.getLayout().getLocalFactors()[position] == 1;
        if (window) {
          if (windowPosition) {
            windowPosition.reset();
            break;
          }
          windowPosition = position;
          continue;
        }
        if (result.getLayout().getTimeFactors()[position] != 1 ||
            result.getLayout().getLaneFactors()[position] != 1 ||
            result.getLayout().getFragmentFactors()[position] != 1 ||
            result.getLayout().getLocalFactors()[position] != 1) {
          windowPosition.reset();
          break;
        }
      }
      if (!windowPosition ||
          result.getShape()[*windowPosition] % facts.group)
        continue;

      // `vlm` starts at a byte address.  If the consumer layout slices one
      // packed group into sub-byte issue windows (for example four lanes of a
      // grouped(8) field), select a byte-aligned load carrier here and leave a
      // typed layout conversion to the consumer representation.  Advancing the
      // pointer by `partOffset / 8` for a four-bit slice would otherwise reread
      // the low half of the same byte.
      const size_t position = *windowPosition;
      auto kernel = conversion->getParentOfType<riscv::KernelOp>();
      const int64_t windowAxis = source.getAxisIds()[position];
      const int64_t windowExtent = source.getShape()[position];
      auto selectedLoadResult = kernel ? byteAlignedBitmaskLoadType(
                                            result, {windowAxis}, {windowExtent},
                                            facts,
                                            kernel.getTarget(), builder)
                                       : std::nullopt;
      if (!selectedLoadResult)
        continue;
      riscv::ValueType loadResult = *selectedLoadResult;

      rewriter.setInsertionPoint(conversion);
      auto zero = mlir::arith::ConstantIndexOp::create(rewriter,
          conversion->getLoc(), 0);
      const bool tail = result.getLayout().getValidity() == "tail";
      const int64_t temporaryGroups = std::max<int64_t>(
          1, (loadResult.getLayout().getLmulEighths() + 7) / 8);
      auto partBitOffsets = riscv::bitmaskWindowPartOffsets(
          loadResult, {windowAxis}, {windowExtent});
      if (!partBitOffsets)
        continue;
      auto window = riscv::RVVBitmaskWindowLoadOp::create(rewriter,
          conversion->getLoc(), loadResult, field.getResult(), zero,
          source.getAxisIds()[*windowPosition],
          rewriter.getDenseI64ArrayAttr(
              {source.getAxisIds()[*windowPosition]}),
          rewriter.getDenseI64ArrayAttr(
              {source.getShape()[*windowPosition]}),
          rewriter.getDenseI64ArrayAttr(*partBitOffsets),
          makeAccess(builder, bitmaskWindowAccessForm(field), facts.mapping, facts.alignment,
                     facts.group, facts.layer, facts.joinFields,
                     facts.joinLowBits, facts.joinRole, facts.bitOffset,
                     facts.storageBits, facts.order, facts.chunkBytes),
          riscv_internal::leaf(
              builder, "rvv", "bitmask-window-load",
              "rvv.bitmask-window-load", "rvv.bitmask-window-load", 0,
              loadResult.getLayout().getRegisterGroups(), temporaryGroups, 0,
              "none", tail ? "agnostic" : "exact"));
      riscv_internal::copyOrigin(conversion, window);
      mlir::Value replacement = window.getResult();
      if (loadResult != result) {
        auto bridge = riscv::ConvertLayoutOp::create(rewriter,
            conversion->getLoc(), result, replacement,
            riscv_internal::layoutConversion(rewriter,
                                             loadResult.getLayout(),
                                             result.getLayout()),
            riscv::AccessAttr(), riscv_internal::unselectedLeaf(rewriter));
        riscv_internal::copyOrigin(conversion, bridge);
        replacement = bridge.getResult();
      }
      conversion->getResult(0).replaceAllUsesWith(replacement);
      rewriter.eraseOp(conversion);
    }
    }

    llvm::SmallVector<riscv::ExtractOp> entryExtracts;
    getOperation().walk(
        [&](riscv::ExtractOp extract) { entryExtracts.push_back(extract); });
    for (riscv::ExtractOp extract : entryExtracts) {
      auto source = mlir::dyn_cast<riscv::ValueType>(extract.getInput().getType());
      auto result = mlir::dyn_cast<riscv::ValueType>(extract.getResult().getType());
      if (!source || !result ||
          (source.getLayout().getCarrier() != "local" &&
           source.getLayout().getCarrier() != "scalar") ||
          extract.getSelectors().size() != source.getAxisIds().size())
        continue;

      auto sourceField = riscv_internal::sourceField(extract.getInput());
      // A scalar tuple is a numerical SSA representation, not addressable
      // payload storage. Only an actual encoded field can supply a memory
      // window from that carrier; computed tuples retain typed extraction.
      if (source.getLayout().getCarrier() == "scalar" && !sourceField)
        continue;
      const auto sourceFacts =
          sourceField ? riscv_internal::fieldFacts(sourceField)
                      : riscv_internal::FieldFacts();
      int64_t sourceAlignment =
          riscv_internal::indexedEntrySourceAlignment(extract.getInput());
      int64_t sourceBitOffset = sourceFacts.bitOffset;
      riscv::ConvertLayoutOp domainResultConversion;
      riscv::ValueType domainResult = result;
      if (result.getLayout().getCarrier() == "scalar" &&
          extract.getResult().hasOneUse()) {
        auto user = *extract.getResult().getUsers().begin();
        auto conversion = mlir::dyn_cast<riscv::ConvertLayoutOp>(user);
        auto converted = conversion
                             ? mlir::dyn_cast<riscv::ValueType>(
                                   conversion.getResult().getType())
                             : riscv::ValueType();
        if (conversion && converted &&
            conversion.getConversion().getEffect() == "pure" &&
            conversion.getConversion().getKind() == "time_to_lane" &&
            converted.getLayout().getCarrier() == "rvv") {
          domainResultConversion = conversion;
          domainResult = converted;
        }
      }
      auto resultElement =
          mlir::dyn_cast<mlir::IntegerType>(domainResult.getElementType());
      size_t domainCursor = 0;
      size_t domainDimension = source.getAxisIds().size();
      riscv::PhysicalPointOp domainPoint;
      bool onlyRetainOrDomain = true;
      for (auto [dimension, selectorAttribute] :
           llvm::enumerate(extract.getSelectors())) {
        llvm::StringRef selector =
            mlir::cast<mlir::StringAttr>(selectorAttribute).getValue();
        if (selector == "all")
          continue;
        if (selector != "domain" || domainPoint ||
            domainCursor >= extract.getIndices().size()) {
          onlyRetainOrDomain = false;
          break;
        }
        domainDimension = dimension;
        domainPoint = extract.getIndices()[domainCursor++]
                          .getDefiningOp<riscv::PhysicalPointOp>();
      }
      if (onlyRetainOrDomain && domainPoint &&
          domainCursor == extract.getIndices().size() && sourceField &&
          resultElement && !resultElement.isSigned() &&
          resultElement.getWidth() == 1 &&
          sourceFacts.mapping == "grouped_layered" &&
          sourceFacts.group > 0 && sourceFacts.layer > 0 &&
          sourceFacts.group == sourceFacts.layer * 8 &&
          sourceFacts.order == "lo_first" && sourceFacts.bitOffset % 8 == 0) {
        llvm::SmallVector<int64_t> retainedAxes;
        llvm::SmallVector<int64_t> retainedShape;
        for (size_t position = 0; position < source.getAxisIds().size();
             ++position) {
          if (position == domainDimension)
            continue;
          retainedAxes.push_back(source.getAxisIds()[position]);
          retainedShape.push_back(source.getShape()[position]);
        }
        auto resultAxes = domainResult.getAxisIds().asArrayRef();
        auto resultShape = domainResult.getShape().asArrayRef();
        if (resultAxes.size() >= retainedAxes.size() &&
            resultShape.size() >= retainedShape.size() &&
            llvm::equal(retainedAxes,
                        resultAxes.take_front(retainedAxes.size())) &&
            llvm::equal(retainedShape,
                        resultShape.take_front(retainedShape.size()))) {
          llvm::SmallVector<int64_t> windowAxes(
              resultAxes.drop_front(retainedAxes.size()).begin(),
              resultAxes.drop_front(retainedAxes.size()).end());
          llvm::SmallVector<int64_t> windowExtents(
              resultShape.drop_front(retainedShape.size()).begin(),
              resultShape.drop_front(retainedShape.size()).end());
          rewriter.setInsertionPoint(extract);
          auto kernel = extract->getParentOfType<riscv::KernelOp>();
          auto selectedLoadResult =
              kernel
                  ? byteAlignedBitmaskLoadType(
                        domainResult, windowAxes, windowExtents,
                        sourceFacts, kernel.getTarget(), builder)
                  : std::nullopt;
          const auto originalLoadResult = selectedLoadResult;
          if (selectedLoadResult)
            selectedLoadResult = separateBitmaskWindowAxes(
                rewriter, *selectedLoadResult,
                source.getAxisIds()[domainDimension], retainedAxes.size(),
                windowAxes, nextAxis);
          auto partBitOffsets =
              selectedLoadResult
                  ? riscv::bitmaskWindowPartOffsets(
                        *selectedLoadResult, windowAxes, windowExtents)
                  : std::nullopt;
          if (selectedLoadResult && partBitOffsets &&
              supportsBitmaskWindowLayout(
                  sourceField, *selectedLoadResult, retainedAxes.size(),
                  windowAxes, windowExtents)) {
            auto byteBase = materializeDomainBitmaskByteBase(
                sourceField, domainPoint, sourceFacts, extract, rewriter);
            if (!byteBase)
              continue;
            riscv::ValueType loadResult = *selectedLoadResult;
            const bool tail = loadResult.getLayout().getValidity() == "tail";
            const int64_t temporaryGroups = std::max<int64_t>(
                1, (loadResult.getLayout().getLmulEighths() + 7) / 8);
            auto window = riscv::RVVBitmaskWindowLoadOp::create(rewriter,
                extract.getLoc(), loadResult, extract.getInput(), *byteBase,
                source.getAxisIds()[domainDimension],
                rewriter.getDenseI64ArrayAttr(windowAxes),
                rewriter.getDenseI64ArrayAttr(windowExtents),
                rewriter.getDenseI64ArrayAttr(*partBitOffsets),
                makeAccess(builder, bitmaskWindowAccessForm(sourceField), sourceFacts.mapping,
                           sourceFacts.alignment, sourceFacts.group,
                           sourceFacts.layer, sourceFacts.joinFields,
                           sourceFacts.joinLowBits, sourceFacts.joinRole,
                           sourceFacts.bitOffset, sourceFacts.storageBits,
                           sourceFacts.order, sourceFacts.chunkBytes),
                riscv_internal::leaf(
                    builder, "rvv", "bitmask-window-load",
                    "rvv.bitmask-window-load", "rvv.bitmask-window-load", 0,
                    loadResult.getLayout().getRegisterGroups(), temporaryGroups,
                    0,
                    "none", tail ? "agnostic" : "exact"));
            riscv_internal::copyOrigin(extract, window);
            mlir::Value replacement = window.getResult();
            if (loadResult != *originalLoadResult) {
              auto restored = riscv::ReshapeOp::create(
                  rewriter, extract.getLoc(), *originalLoadResult, replacement,
                  loadResult.getAxisIds(), mlir::DenseI64ArrayAttr());
              riscv_internal::copyOrigin(extract, restored);
              replacement = restored.getResult();
            }
            if (*originalLoadResult != domainResult) {
              auto bridge = riscv::ConvertLayoutOp::create(rewriter,
                  extract.getLoc(), domainResult, replacement,
                  riscv_internal::layoutConversion(
                      rewriter, originalLoadResult->getLayout(),
                      domainResult.getLayout()),
                  riscv::AccessAttr(),
                  riscv_internal::unselectedLeaf(rewriter));
              riscv_internal::copyOrigin(extract, bridge);
              replacement = bridge.getResult();
            }
            if (domainResultConversion) {
              domainResultConversion.getResult().replaceAllUsesWith(replacement);
              rewriter.eraseOp(domainResultConversion);
            } else {
              extract.getResult().replaceAllUsesWith(replacement);
            }
            rewriter.eraseOp(extract);
            continue;
          }
        }
      }

      if (nestedDomainOnly)
        continue;

      size_t indexCursor = 0;
      size_t gatherDimension = source.getAxisIds().size();
      mlir::Value gatherIndex;
      bool onlyRetainOrGather = true;
      for (auto [dimension, selectorAttribute] :
           llvm::enumerate(extract.getSelectors())) {
        llvm::StringRef selector =
            mlir::cast<mlir::StringAttr>(selectorAttribute).getValue();
        if (selector == "all")
          continue;
        if (selector != "gather" || gatherIndex ||
            indexCursor >= extract.getIndices().size()) {
          onlyRetainOrGather = false;
          break;
        }
        gatherDimension = dimension;
        gatherIndex = extract.getIndices()[indexCursor++];
      }
      if (!onlyRetainOrGather || !gatherIndex ||
          indexCursor != extract.getIndices().size())
        continue;
      llvm::SmallVector<int64_t> retainedAxes;
      llvm::SmallVector<int64_t> retainedShape;
      for (size_t position = 0; position < source.getAxisIds().size(); ++position) {
        if (position == gatherDimension)
          continue;
        retainedAxes.push_back(source.getAxisIds()[position]);
        retainedShape.push_back(source.getShape()[position]);
      }
      rewriter.setInsertionPoint(extract);
      auto sourceElement =
          mlir::dyn_cast<mlir::IntegerType>(result.getElementType());
      if (sourceField && sourceElement && !sourceElement.isSigned() &&
          sourceElement.getWidth() == 1 &&
          sourceFacts.mapping == "grouped_layered" &&
          sourceFacts.group > 0 && sourceFacts.layer > 0 &&
          sourceFacts.group == sourceFacts.layer * 8) {
        auto bitmaskWindow = materializeAffineWindowBase(
            gatherIndex, result, retainedAxes.size(), sourceFacts.group,
            sourceFacts.layer, extract, rewriter);
        auto kernel = extract->getParentOfType<riscv::KernelOp>();
        auto selectedLoadResult =
            bitmaskWindow && kernel
                ? byteAlignedBitmaskLoadType(
                      result, bitmaskWindow->axes, bitmaskWindow->extents,
                      sourceFacts, kernel.getTarget(), builder)
                : std::nullopt;
        const auto originalLoadResult = selectedLoadResult;
        if (selectedLoadResult)
          selectedLoadResult = separateBitmaskWindowAxes(
              rewriter, *selectedLoadResult,
              source.getAxisIds()[gatherDimension], retainedAxes.size(),
              bitmaskWindow->axes, nextAxis);
        if (bitmaskWindow && selectedLoadResult &&
            supportsBitmaskWindowLayout(
                sourceField, *selectedLoadResult, retainedAxes.size(),
                bitmaskWindow->axes, bitmaskWindow->extents)) {
          riscv::ValueType loadResult = *selectedLoadResult;
          auto partBitOffsets = riscv::bitmaskWindowPartOffsets(
              loadResult, bitmaskWindow->axes, bitmaskWindow->extents);
          if (!partBitOffsets)
            continue;
          const bool tail = loadResult.getLayout().getValidity() == "tail";
          const int64_t temporaryGroups = std::max<int64_t>(
              1, (loadResult.getLayout().getLmulEighths() + 7) / 8);
          auto window = riscv::RVVBitmaskWindowLoadOp::create(rewriter,
              extract.getLoc(), loadResult, extract.getInput(),
              bitmaskWindow->base, source.getAxisIds()[gatherDimension],
              rewriter.getDenseI64ArrayAttr(bitmaskWindow->axes),
              rewriter.getDenseI64ArrayAttr(bitmaskWindow->extents),
              rewriter.getDenseI64ArrayAttr(*partBitOffsets),
              makeAccess(builder, bitmaskWindowAccessForm(sourceField), sourceFacts.mapping,
                         sourceFacts.alignment, sourceFacts.group,
                         sourceFacts.layer, sourceFacts.joinFields,
                         sourceFacts.joinLowBits, sourceFacts.joinRole,
                         sourceFacts.bitOffset, sourceFacts.storageBits,
                         sourceFacts.order, sourceFacts.chunkBytes),
              riscv_internal::leaf(
                  builder, "rvv", "bitmask-window-load",
                  "rvv.bitmask-window-load", "rvv.bitmask-window-load", 0,
                  loadResult.getLayout().getRegisterGroups(), temporaryGroups, 0,
                  "none", tail ? "agnostic" : "exact"));
          riscv_internal::copyOrigin(extract, window);
          mlir::Value replacement = window.getResult();
          if (loadResult != *originalLoadResult) {
            auto restored = riscv::ReshapeOp::create(
                rewriter, extract.getLoc(), *originalLoadResult, replacement,
                loadResult.getAxisIds(), mlir::DenseI64ArrayAttr());
            riscv_internal::copyOrigin(extract, restored);
            replacement = restored.getResult();
          }
          if (*originalLoadResult != result) {
            auto bridge = riscv::ConvertLayoutOp::create(rewriter,
                extract.getLoc(), result, replacement,
                riscv_internal::layoutConversion(
                    rewriter, originalLoadResult->getLayout(), result.getLayout()),
                riscv::AccessAttr(), riscv_internal::unselectedLeaf(rewriter));
            riscv_internal::copyOrigin(extract, bridge);
            replacement = bridge.getResult();
          }
          mlir::Value fullIndices = gatherIndex;
          extract.getResult().replaceAllUsesWith(replacement);
          rewriter.eraseOp(extract);
          llvm::DenseSet<mlir::Operation *> visited;
          eraseDeadRegularIndexChain(fullIndices, visited, rewriter);
          continue;
        }
      }
      auto directWindow = materializeAffineUnitWindowBase(
          gatherIndex, result, retainedAxes.size(), extract, rewriter);
      const auto sourceAxes = source.getAxisIds().asArrayRef();
      const int64_t sourceAxis = source.getAxisIds()[gatherDimension];
      auto unitEntryAxesMatchSource = [&](llvm::ArrayRef<int64_t> entryAxes,
                                          int64_t payloadAxis) {
        // Entry coordinates are new logical axes.  The payload coordinate may
        // either be new as well, or rebind the one source axis being projected:
        // [entry, payload] -> entry * payload_extent + payload.  In the latter
        // case it still denotes a unit contiguous suffix, not an indexed load.
        return llvm::none_of(entryAxes, [&](int64_t axis) {
                 return llvm::is_contained(sourceAxes, axis);
               }) &&
               (!llvm::is_contained(sourceAxes, payloadAxis) ||
                payloadAxis == sourceAxis);
      };
      if (directWindow && sourceField &&
          unitEntryAxesMatchSource(
              directWindow->entryAxes, result.getAxisIds().asArrayRef().back()) &&
          supportsUnitEntryWindowLayout(
              result, retainedAxes.size(), directWindow->entryAxes,
              directWindow->entryExtents,
              result.getAxisIds().asArrayRef().back(),
              result.getShape().asArrayRef().back())) {
        auto active = riscv_internal::activeNumericExtents(rewriter, extract.getResult());
        if (mlir::failed(active)) {
          extract.emitError("unit entry window requires a proven rectangular active domain");
          failed = true;
          continue;
        }
        auto window = riscv::RVVUnitEntryWindowLoadOp::create(rewriter,
            extract.getLoc(), result, extract.getInput(), directWindow->base,
            source.getAxisIds()[gatherDimension],
            rewriter.getDenseI64ArrayAttr(directWindow->entryAxes),
            rewriter.getDenseI64ArrayAttr(directWindow->entryExtents),
            result.getAxisIds().asArrayRef().back(),
            result.getShape().asArrayRef().back(),
            result.getShape().asArrayRef().back(),
            makeAccess(builder, "unit", "natural", 1),
            riscv_internal::leaf(
                builder, "rvv", "unit-entry-window-load",
                "rvv.unit-entry-window-load", "rvv.unit-entry-window-load", 0,
                result.getLayout().getRegisterGroups()), *active);
        riscv_internal::copyOrigin(extract, window);
        mlir::Value fullIndices = gatherIndex;
        extract.getResult().replaceAllUsesWith(window.getResult());
        rewriter.eraseOp(extract);
        llvm::DenseSet<mlir::Operation *> visited;
        eraseDeadRegularIndexChain(fullIndices, visited, rewriter);
        continue;
      }
      auto resultReplicas = riscv_internal::staticProduct(
          result.getLayout().getReplicaFactors().asArrayRef());
      // An affine byte-identity field window with register replicas is a
      // field-to-register relation, not an arbitrary indexed entry lookup.
      // Keep the extract until the replica-storage owner can materialize one
      // typed field-to-register relation for all replicas instead of issuing
      // an unrelated indexed entry load for each consumer part.
      if (directWindow && sourceField &&
          isNaturalByteIdentity(sourceFacts, source.getElementType()) &&
          result.getLayout().getCarrier() == "rvv" && resultReplicas &&
          *resultReplicas > 1)
        continue;
      auto plan = riscv_internal::analyzeIndexedEntryRelation(
          gatherIndex, result, retainedAxes, retainedShape);
      if (!plan)
        continue;
      auto entryIndices =
          materializeEntryIndices(*plan, extract, result, rewriter);
      if (mlir::failed(entryIndices)) {
        failed = true;
        continue;
      }
      auto unitWindow = materializeUnitEntryWindowBase(
          *entryIndices, result, plan->payloadAxis, plan->payloadExtent,
          plan->entryStride, extract, rewriter);
      const size_t retainedAxisCount = source.getAxisIds().size() - 1;
      if (unitWindow && sourceField &&
          unitEntryAxesMatchSource(unitWindow->entryAxes, plan->payloadAxis) &&
          supportsUnitEntryWindowLayout(
              result, retainedAxisCount, unitWindow->entryAxes,
              unitWindow->entryExtents, plan->payloadAxis,
              plan->payloadExtent)) {
        auto active = riscv_internal::activeNumericExtents(rewriter, extract.getResult());
        if (mlir::failed(active)) {
          extract.emitError("unit entry window requires a proven rectangular active domain");
          failed = true;
          continue;
        }
        auto window = riscv::RVVUnitEntryWindowLoadOp::create(rewriter,
            extract.getLoc(), result, extract.getInput(), unitWindow->base,
            source.getAxisIds()[gatherDimension],
            rewriter.getDenseI64ArrayAttr(unitWindow->entryAxes),
            rewriter.getDenseI64ArrayAttr(unitWindow->entryExtents),
            plan->payloadAxis, plan->payloadExtent,
            plan->entryStride, makeAccess(builder, "unit", "natural", 1),
            riscv_internal::leaf(
                builder, "rvv", "unit-entry-window-load",
                "rvv.unit-entry-window-load", "rvv.unit-entry-window-load", 0,
                result.getLayout().getRegisterGroups()), *active);
        riscv_internal::copyOrigin(extract, window);
        mlir::Value fullIndices = gatherIndex;
        extract.getResult().replaceAllUsesWith(window.getResult());
        rewriter.eraseOp(extract);
        llvm::DenseSet<mlir::Operation *> visited;
        eraseDeadRegularIndexChain(fullIndices, visited, rewriter);
        continue;
      }
      mlir::Type entryType = (*entryIndices).getType();
      if (!supportsIndexedEntryLoad(*plan, entryType, result,
                                    sourceAlignment, sourceBitOffset)) {
        llvm::DenseSet<mlir::Operation *> visited;
        eraseDeadRegularIndexChain(*entryIndices, visited, rewriter);
        continue;
      }
      auto byteStride = entryByteStride(*plan, result);
      if (!byteStride) {
        extract.emitError(
            "indexed entry relation has no exact byte-address stride");
        failed = true;
        continue;
      }
      auto entryOffsets = materializeEntryByteOffsets(
          *entryIndices, *byteStride, extract, rewriter);
      if (mlir::failed(entryOffsets)) {
        failed = true;
        continue;
      }
      auto physicalEntryType = mlir::dyn_cast<riscv::ValueType>(entryType);
      const bool vectorEntries = physicalEntryType &&
                                 physicalEntryType.getLayout().getCarrier() ==
                                     "rvv";
      const IndexedEntryPhysicalChoice choice =
          selectIndexedEntryPhysicalChoice(builder, result, vectorEntries,
                                           extract.getInput(), *entryOffsets,
                                           *byteStride);
      auto entryLoad = riscv::RVVIndexedEntryLoadOp::create(rewriter,
          extract.getLoc(), result, extract.getInput(), *entryOffsets,
          source.getAxisIds()[gatherDimension], plan->payloadAxis,
          plan->payloadExtent, *byteStride,
          choice.access, choice.leaf);
      riscv_internal::copyOrigin(extract, entryLoad);
      mlir::Value fullIndices = gatherIndex;
      extract.getResult().replaceAllUsesWith(entryLoad.getResult());
      rewriter.eraseOp(extract);
      llvm::DenseSet<mlir::Operation *> visited;
      eraseDeadRegularIndexChain(fullIndices, visited, rewriter);
    }

    if (!nestedDomainOnly) getOperation().walk([&](riscv::ExtractOp operation) {
      if (operation.getLeaf().getEngine() == "unselected")
        planExtractAccess(operation, true);
    });

    if (nestedDomainOnly) {
      failed |= mlir::failed(materializeLocalEntrySources(getOperation(), rewriter));
      if (failed)
        signalPassFailure();
      return;
    }

    llvm::SmallVector<RegularGatherCandidate> regularCandidates;
    llvm::SmallVector<riscv::ExtractOp> extracts;
    getOperation().walk(
        [&](riscv::ExtractOp extract) { extracts.push_back(extract); });
    for (riscv::ExtractOp extract : extracts) {
      RegularGatherCandidate candidate;
      candidate.extract = extract;
      mlir::Value source = riscv_internal::stripRepresentationConversions(
          extract.getInput(), &candidate.inputConversions);
      candidate.field = source.getDefiningOp<riscv::FieldOp>();
      if (extract.getResult().hasOneUse())
        candidate.resultConversion = mlir::dyn_cast<riscv::ConvertLayoutOp>(
            *extract.getResult().getUsers().begin());
      mlir::Type selectedResultType = candidate.resultConversion
                                          ? candidate.resultConversion.getResult().getType()
                                          : extract.getResult().getType();
      candidate.resultType =
          mlir::dyn_cast<riscv::ValueType>(selectedResultType);
      const llvm::StringRef fieldMapping =
          candidate.field ? candidate.field.getAccess().getMapping()
                          : llvm::StringRef();
      if (!candidate.field || !candidate.resultType ||
          candidate.resultType.getLayout().getCarrier() != "rvv" ||
          extract.getAccess().getForm() != "indexed" ||
          (fieldMapping != "natural" && fieldMapping != "joined"))
        continue;

      size_t indexCursor = 0;
      size_t gatherDimension = extract.getSelectors().size();
      unsigned gatherCount = 0;
      bool onlyFreeAxes = true;
      bool alreadyRegular = false;
      llvm::SmallVector<mlir::Attribute> regularSelectors;
      for (auto [dimension, selectorAttribute] :
           llvm::enumerate(extract.getSelectors())) {
        llvm::StringRef selector =
            mlir::cast<mlir::StringAttr>(selectorAttribute).getValue();
        if (selector == "all") {
          regularSelectors.push_back(selectorAttribute);
          continue;
        }
        if (selector == "regular") {
          ++gatherCount;
          gatherDimension = dimension;
          alreadyRegular = true;
          regularSelectors.push_back(selectorAttribute);
          continue;
        }
        if (indexCursor >= extract.getIndices().size()) {
          onlyFreeAxes = false;
          break;
        }
        mlir::Value index = extract.getIndices()[indexCursor++];
        if (selector == "gather") {
          ++gatherCount;
          gatherDimension = dimension;
          candidate.index = index;
          regularSelectors.push_back(builder.getStringAttr("regular"));
        } else {
          onlyFreeAxes = false;
        }
      }
      std::optional<RegularIndex> pattern;
      if (onlyFreeAxes && gatherCount == 1 &&
          indexCursor == extract.getIndices().size()) {
        if (alreadyRegular) {
          auto attribute = extract->getAttrOfType<mlir::DenseI64ArrayAttr>(
              "index_pattern");
          if (attribute && attribute.size() == 3)
            pattern = RegularIndex{{}, attribute[0], attribute[1], attribute[2]};
        } else {
          pattern = riscv_internal::analyzeRegularIndexRelation(candidate.index);
        }
      }
      if (!pattern || pattern->base < 0 || pattern->stride != 1 ||
          pattern->repeat <= 0 ||
          gatherDimension >= candidate.resultType.getShape().size() ||
          gatherDimension >=
              candidate.resultType.getLayout().getLaneFactors().size())
        continue;

      auto input = mlir::dyn_cast<riscv::ValueType>(extract.getInput().getType());
      if (!input || gatherDimension >= input.getShape().size())
        continue;
      auto fieldType =
          mlir::dyn_cast<riscv::ValueType>(candidate.field.getResult().getType());
      if (!fieldType || gatherDimension >= fieldType.getAxisIds().size())
        continue;
      candidate.sourceAxis = fieldType.getAxisIds()[gatherDimension];
      // Replacing a shaped gather with a regular extract removes the explicit
      // index value, so the field itself must already carry the result axes.
      // A gather may legitimately introduce a new logical axis (for example a
      // typed table-entry coordinate).  That relation cannot become a bare
      // regular selector, but it can still become a typed regular-repeat
      // load/gather carrying distinct source and result axes.
      const bool preservesSourceAxes =
          fieldType.getShape().size() == candidate.resultType.getShape().size() &&
          fieldType.getAxisIds() == candidate.resultType.getAxisIds();
      bool preservesFreeAxes = true;
      if (preservesSourceAxes)
        for (size_t dimension = 0; dimension < fieldType.getShape().size();
             ++dimension)
          if (dimension != gatherDimension &&
              fieldType.getShape()[dimension] !=
                candidate.resultType.getShape()[dimension]) {
            preservesFreeAxes = false;
            break;
          }
      if (!preservesFreeAxes)
        continue;
      // A joined metadata window must fit its gather carrier. When one full
      // logical axis spans several fractional carriers, use the smallest
      // wider carrier for that same window, then explicitly restore the
      // consumer's representation below. No extra field elements are read.
      auto layout = candidate.resultType.getLayout();
      if (fieldMapping == "joined" && pattern->repeat == 1 &&
          candidate.resultType.getShape().size() == 1 &&
          layout.getCarrier() == "rvv" && layout.getValidity() == "full" &&
          layout.getSew() == 8 && layout.getReplicaGroup() == 1 &&
          layout.getTimeFactors()[0] > 1 && layout.getReplicaFactors()[0] == 1 &&
          layout.getFragmentFactors()[0] == 1 && layout.getLocalFactors()[0] == 1 &&
          layout.getLaneFactors()[0] > 1 && candidate.resultType.getShape()[0] > 0 &&
          candidate.resultType.getShape()[0] % layout.getLaneFactors()[0] == 0 &&
          candidate.resultType.getShape()[0] / layout.getLaneFactors()[0] ==
              layout.getTimeFactors()[0]) {
        const int64_t extent = candidate.resultType.getShape()[0];
        auto target = extract->getParentOfType<riscv::KernelOp>().getTarget();
        for (int64_t lmul = layout.getLmulEighths(); lmul > 0 && lmul <= 8; lmul *= 2) {
          auto widened = riscv::LayoutAttr::get(
              rewriter.getContext(), "rvv", candidate.resultType.getAxisIds(),
              rewriter.getDenseI64ArrayAttr({1}), rewriter.getDenseI64ArrayAttr({extent}),
              rewriter.getDenseI64ArrayAttr({1}), rewriter.getDenseI64ArrayAttr({1}),
              rewriter.getDenseI64ArrayAttr({1}), layout.getSew(), lmul, extent,
              (lmul + 7) / 8, "full");
          if (!riscv::supportsRVVLayout(target, widened))
            continue;
          candidate.resultType = riscv::ValueType::get(
              rewriter.getContext(), candidate.resultType.getElementType(),
              candidate.resultType.getShape(), candidate.resultType.getAxisIds(), widened);
          break;
        }
      }
      candidate.lanes =
          candidate.resultType.getLayout().getLaneFactors()[gatherDimension];
      candidate.reductionAxis = candidate.resultType.getAxisIds()[gatherDimension];
      const int64_t time =
          candidate.resultType.getLayout().getTimeFactors()[gatherDimension];
      auto totalTime = positiveProduct(
          candidate.resultType.getLayout().getTimeFactors().asArrayRef());
      if (candidate.lanes <= 1 || time <= 0 || !totalTime || *totalTime != time ||
          candidate.resultType.getShape()[gatherDimension] !=
              candidate.lanes * time ||
          (pattern->repeat % candidate.lanes &&
           candidate.lanes % pattern->repeat))
        continue;
      candidate.base = pattern->base;
      candidate.stride = pattern->stride;
      candidate.repeat = pattern->repeat;
      candidate.dynamicBase = pattern->dynamicBase;
      bool bounded = true;
      for (int64_t stream = 0; stream < time; ++stream) {
        const int64_t logicalOffset = stream * candidate.lanes;
        int64_t base = candidate.base +
                       (logicalOffset / candidate.repeat) * candidate.stride;
        int64_t last = base +
                       ((candidate.lanes - 1) / candidate.repeat) *
                           candidate.stride;
        bounded &= base >= 0 && last >= base &&
                   last < input.getShape()[gatherDimension];
        candidate.partBases.push_back(base);
      }
      if (!bounded)
        continue;
      auto fieldEncoding = mlir::dyn_cast<kernel::EncodingType>(
          riscv_internal::logicalElement(candidate.field.getOwner().getType()));
      // The regular window leaf reads complete natural words contiguously.
      // Byte-interleaved records require their explicit indexed-byte transfer;
      // a logical arithmetic progression does not prove contiguous storage.
      if (fieldEncoding && riscv_internal::interleaveRows(candidate.field, fieldEncoding) > 1 &&
          fieldMapping == "natural" && candidate.lanes > candidate.repeat)
        continue;
      // index_pattern is a static mapping. A dynamic base must remain an SSA
      // operand of the indexed/regular-repeat read, including after unrolling.
      if (!alreadyRegular && !candidate.dynamicBase && preservesSourceAxes &&
          fieldMapping == "natural") {
        rewriter.setInsertionPoint(extract);
        auto replacement = riscv::ExtractOp::create(rewriter,
            extract.getLoc(), selectedResultType, candidate.field.getResult(),
            mlir::ValueRange{}, rewriter.getArrayAttr(regularSelectors),
            extract.getAccess(), extract.getLeaf());
        replacement->setAttr(
            "index_pattern",
            rewriter.getDenseI64ArrayAttr(
                {pattern->base, pattern->stride, pattern->repeat}));
        riscv_internal::copyOrigin(extract, replacement);
        if (auto canonical = extract->getAttr("canonical_op"))
          replacement->setAttr("canonical_op", canonical);
        if (candidate.resultConversion) {
          candidate.resultConversion.getResult().replaceAllUsesWith(
              replacement.getResult());
          rewriter.eraseOp(candidate.resultConversion);
        } else {
          extract.getResult().replaceAllUsesWith(replacement.getResult());
        }
        rewriter.eraseOp(extract);
        for (riscv::ConvertLayoutOp inputConversion :
             llvm::reverse(candidate.inputConversions))
          if (inputConversion.getResult().use_empty())
            rewriter.eraseOp(inputConversion);
        llvm::DenseSet<mlir::Operation *> visited;
        eraseDeadRegularIndexChain(candidate.index, visited, rewriter);
        continue;
      }
      // A unit-repeat natural index is already a complete direct load form.
      // A joined field still needs a typed physical load because one logical
      // element is reconstructed from the joined byte geometry.
      if (candidate.repeat == 1 && fieldMapping == "natural")
        continue;
      candidate.resultConversion = {};
      candidate.inputConversions.clear();
      candidate.index = {};
      regularCandidates.push_back(std::move(candidate));
    }

    llvm::DenseSet<mlir::Operation *> consumedRegular;
    for (size_t candidateIndex = 0; candidateIndex < regularCandidates.size();
         ++candidateIndex) {
      RegularGatherCandidate &first = regularCandidates[candidateIndex];
      if (consumedRegular.contains(first.extract.getOperation()))
        continue;
      llvm::SmallVector<RegularGatherCandidate *> group{&first};
      consumedRegular.insert(first.extract.getOperation());
      for (size_t otherIndex = candidateIndex + 1;
           otherIndex < regularCandidates.size(); ++otherIndex) {
        RegularGatherCandidate &other = regularCandidates[otherIndex];
        if (consumedRegular.contains(other.extract.getOperation()) ||
            other.extract->getBlock() != first.extract->getBlock() ||
            other.field != first.field ||
            other.sourceAxis != first.sourceAxis ||
            other.repeat != first.repeat ||
            other.stride != first.stride || other.lanes != first.lanes ||
            other.dynamicBase != first.dynamicBase ||
            other.reductionAxis != first.reductionAxis ||
            other.resultType.getElementType() != first.resultType.getElementType() ||
            other.resultType.getLayout() != first.resultType.getLayout())
          continue;
        bool movable = true;
        for (mlir::Operation *cursor = first.extract->getNextNode(); cursor &&
             cursor != other.extract.getOperation(); cursor = cursor->getNextNode())
          movable &= canMoveReadBefore(cursor);
        if (!movable)
          continue;
        group.push_back(&other);
        consumedRegular.insert(other.extract.getOperation());
      }

      int64_t sourceBase = std::numeric_limits<int64_t>::max();
      int64_t sourceEnd = -1;
      for (RegularGatherCandidate *candidate : group)
        for (int64_t base : candidate->partBases) {
          sourceBase = std::min(sourceBase, base);
          sourceEnd = std::max(
              sourceEnd,
              base + (candidate->lanes - 1) / candidate->repeat);
        }
      const int64_t sourceCount = sourceEnd - sourceBase + 1;
      if (sourceBase < 0 || sourceCount <= 0 || sourceCount > first.lanes) {
        for (RegularGatherCandidate *candidate : group)
          consumedRegular.erase(candidate->extract.getOperation());
        continue;
      }

      llvm::SmallVector<mlir::Type> resultTypes;
      llvm::SmallVector<mlir::Attribute> partBases;
      for (RegularGatherCandidate *candidate : group) {
        resultTypes.push_back(candidate->resultType);
        llvm::SmallVector<int64_t> relative(candidate->partBases);
        for (int64_t &base : relative)
          base -= sourceBase;
        partBases.push_back(rewriter.getDenseI64ArrayAttr(relative));
      }
      const bool joined = first.field.getAccess().getMapping() == "joined";
      const int64_t temporaryGroups =
          (joined ? 3 : 2) *
          first.resultType.getLayout().getRegisterGroups();
      const bool powerOfTwo =
          first.repeat > 0 && (first.repeat & (first.repeat - 1)) == 0;
      const int64_t joinedGroup = first.field.getAccess().getGroupSize();
      const bool joinedGroupPowerOfTwo =
          joined && joinedGroup > 0 &&
          (joinedGroup & (joinedGroup - 1)) == 0;
      const llvm::StringRef instruction =
          joined && first.lanes > first.repeat
              ? joinedGroupPowerOfTwo
                    ? "rvv.regular-repeat-joined-gather.pow2"
                    : "rvv.regular-repeat-joined-gather.div"
          : joined ? "rvv.regular-repeat-joined-broadcast"
              : first.lanes <= first.repeat
                    ? "rvv.regular-repeat-broadcast"
                    : powerOfTwo ? "rvv.regular-repeat-gather.pow2"
                                 : "rvv.regular-repeat-gather.div";
      rewriter.setInsertionPoint(first.extract);
      mlir::Value sourceBaseValue = first.dynamicBase;
      if (!sourceBaseValue)
        sourceBaseValue = mlir::arith::ConstantIndexOp::create(rewriter,
            first.extract.getLoc(), sourceBase);
      else if (sourceBase != 0) {
        mlir::Type element = sourceBaseValue.getType();
        mlir::TypedAttr constant;
        if (element.isIndex())
          constant = rewriter.getIndexAttr(sourceBase);
        else if (auto integer = mlir::dyn_cast<mlir::IntegerType>(element))
          constant = rewriter.getIntegerAttr(integer, sourceBase);
        if (!constant) {
          for (RegularGatherCandidate *candidate : group)
            consumedRegular.erase(candidate->extract.getOperation());
          continue;
        }
        auto offset = riscv::ConstantOp::create(rewriter,
            first.extract.getLoc(), element, constant);
        sourceBaseValue = riscv::BinaryOp::create(rewriter,
            first.extract.getLoc(), element, sourceBaseValue,
            offset.getResult(), "add", riscv_internal::unselectedLeaf(rewriter));
      }

      llvm::SmallVector<mlir::Value> indices;
      if (first.lanes > first.repeat) {
        llvm::SmallVector<mlir::Type> indexTypes;
        int64_t indexGroups = 0;
        for (mlir::Type resultType : resultTypes) {
          auto indexType = repeatIndexType(
              rewriter, mlir::cast<riscv::ValueType>(resultType));
          if (!indexType) {
            for (RegularGatherCandidate *candidate : group)
              consumedRegular.erase(candidate->extract.getOperation());
            indexTypes.clear();
            break;
          }
          indexTypes.push_back(indexType);
          indexGroups += indexType.getLayout().getRegisterGroups();
        }
        if (indexTypes.empty())
          continue;
        if (auto reductionLoop =
                first.extract->getParentOfType<mlir::scf::ForOp>())
          rewriter.setInsertionPoint(reductionLoop);
        else
          rewriter.setInsertionPoint(first.extract);
        llvm::StringRef indexInstruction =
            powerOfTwo ? "rvv.regular-repeat-index.pow2"
                       : "rvv.regular-repeat-index.div";
        auto indexOp = riscv::RVVRegularRepeatIndexOp::create(rewriter,
            first.extract.getLoc(), indexTypes, first.reductionAxis,
            first.repeat, rewriter.getArrayAttr(partBases),
            riscv_internal::leaf(rewriter, "rvv", "regular-repeat-index",
                                 indexInstruction, indexInstruction, 0,
                                 indexGroups, 1, 0, "none", "exact",
                                 {first.reductionAxis, first.repeat}));
        riscv_internal::copyOrigin(first.extract, indexOp);
        indices.append(indexOp.getResults().begin(), indexOp.getResults().end());
      }
      rewriter.setInsertionPoint(first.extract);
      auto gather = riscv::RVVRegularRepeatGatherOp::create(rewriter,
          first.extract.getLoc(), resultTypes, first.field.getResult(),
          indices, first.sourceAxis, first.reductionAxis, sourceBaseValue,
          sourceCount, first.repeat,
          rewriter.getArrayAttr(partBases), first.field.getAccess(),
          riscv_internal::leaf(
              rewriter, "rvv", "regular-repeat-gather",
              instruction, instruction,
              mlir::cast<riscv::ValueType>(first.field.getResult().getType())
                  .getLayout()
                  .getRegisterGroups(),
              0, temporaryGroups, 0, "none", "exact",
              {first.sourceAxis, first.reductionAxis, sourceCount,
               first.repeat}));
      riscv_internal::copyOrigin(first.extract, gather);
      if (riscv::supportsRVVJoinedUnitGather(gather)) {
        const int64_t width = riscv_internal::logicalBitWidth(first.resultType.getElementType());
        const auto access = first.field.getAccess();
        const int64_t low = access.getJoinLowBits();
        const int64_t role = access.getOrder() == "lo_first"
                                 ? access.getJoinRole()
                                 : access.getJoinFields() - 1 - access.getJoinRole();
        const int64_t lowMask = (role + 1) * low == 8 ? 0 : (int64_t{1} << low) - 1;
        const int64_t highMask = 2 * width - low == 8 ? 0 : (int64_t{1} << (width - low)) - 1;
        gather.setLeafAttr(riscv_internal::leaf(
            rewriter, "rvv", "regular-repeat-gather",
            "rvv.regular-repeat-joined-unit", "rvv.regular-repeat-joined-unit",
            mlir::cast<riscv::ValueType>(first.field.getResult().getType())
                .getLayout().getRegisterGroups(),
            0, 4 * first.resultType.getLayout().getRegisterGroups(), 0,
            "none", "exact",
            {first.sourceAxis, first.reductionAxis, sourceCount, first.repeat,
             lowMask, highMask}));
      }

      for (auto [index, candidate] : llvm::enumerate(group)) {
        mlir::Value replacement = gather.getResults()[index];
        auto original = mlir::cast<riscv::ValueType>(candidate->extract.getResult().getType());
        if (!candidate->resultConversion && replacement.getType() != original) {
          auto restored = riscv::ConvertLayoutOp::create(rewriter,
              candidate->extract.getLoc(), original, replacement,
              riscv_internal::layoutConversion(rewriter, candidate->resultType.getLayout(),
                                               original.getLayout()),
              riscv::AccessAttr(), riscv_internal::unselectedLeaf(rewriter));
          riscv_internal::copyOrigin(candidate->extract, restored);
          replacement = restored.getResult();
        }
        if (candidate->resultConversion) {
          candidate->resultConversion.getResult().replaceAllUsesWith(replacement);
          rewriter.eraseOp(candidate->resultConversion);
        } else {
          candidate->extract.getResult().replaceAllUsesWith(replacement);
        }
        rewriter.eraseOp(candidate->extract);
        for (riscv::ConvertLayoutOp inputConversion :
             llvm::reverse(candidate->inputConversions))
          if (inputConversion.getResult().use_empty())
            rewriter.eraseOp(inputConversion);
        if (candidate->index) {
          llvm::DenseSet<mlir::Operation *> visited;
          eraseDeadRegularIndexChain(candidate->index, visited, rewriter);
        }
      }
    }

    llvm::SmallVector<riscv::RVVRegularRepeatGatherOp> repeatedGathers;
    getOperation().walk([&](riscv::RVVRegularRepeatGatherOp gather) {
      repeatedGathers.push_back(gather);
    });
    for (riscv::RVVRegularRepeatGatherOp gather : repeatedGathers) {
      if (gather.getResults().size() != 1 || !gather.getIndices().empty())
        continue;
      mlir::Value root = gather.getResults().front();
      riscv::ConvertLayoutOp conversion;
      if (root.hasOneUse()) {
        conversion = mlir::dyn_cast<riscv::ConvertLayoutOp>(
            *root.getUsers().begin());
        if (conversion && conversion.getConversion().getEffect() == "pure")
          root = conversion.getResult();
        else
          conversion = {};
      }
      auto targetType = mlir::dyn_cast<riscv::ValueType>(root.getType());
      if (!targetType || targetType.getLayout().getCarrier() != "rvv")
        continue;
      auto axis = llvm::find(targetType.getAxisIds().asArrayRef(),
                             gather.getReductionAxis());
      if (axis == targetType.getAxisIds().asArrayRef().end())
        continue;
      const size_t axisPosition = static_cast<size_t>(
          axis - targetType.getAxisIds().asArrayRef().begin());
      const int64_t lanes =
          targetType.getLayout().getLaneFactors()[axisPosition];
      const int64_t axisTime =
          targetType.getLayout().getTimeFactors()[axisPosition];
      auto timeParts = positiveProduct(
          targetType.getLayout().getTimeFactors().asArrayRef());
      auto replicas = positiveProduct(
          targetType.getLayout().getReplicaFactors().asArrayRef());
      if (lanes <= 0 || lanes > gather.getRepeat() ||
          gather.getRepeat() % lanes || !timeParts || !replicas ||
          *timeParts != axisTime || *replicas != 1 ||
          llvm::any_of(llvm::enumerate(targetType.getShape().asArrayRef()), [&](const auto &item) {
            return item.index() != axisPosition && item.value() > 1;
          }))
        continue;
      auto usePlan = planScalarRepeatUses(root);
      auto scalarType = repeatedScalarSupplyType(rewriter, targetType);
      if (!usePlan || !scalarType)
        continue;
      auto recordPositions = riscv::regularRepeatRecordPositions(
          gather.getField().getType(), scalarType, gather.getSourceAxis(),
          gather.getReductionAxis());
      // A record supply represents every logical coordinate explicitly. The
      // scalar-window broadcast below is legal only without a record prefix;
      // keep the selected vector supply until that prefix has been projected.
      if (recordPositions && !recordPositions->empty())
        continue;
      llvm::SmallVector<int64_t> partBases;
      partBases.reserve(*replicas * *timeParts);
      bool inBounds = true;
      for (int64_t replica = 0; replica < *replicas; ++replica)
        for (int64_t stream = 0; stream < *timeParts; ++stream) {
          const int64_t base = stream * lanes / gather.getRepeat();
          inBounds &= base >= 0 && base < gather.getSourceCount();
          partBases.push_back(base);
        }
      if (!inBounds || !materializeScalarRepeatUse(*usePlan, rewriter))
        continue;
      rewriter.setInsertionPoint(gather);
      auto scalarLoad = riscv::RVVRegularRepeatScalarLoadOp::create(rewriter,
          gather.getLoc(), scalarType, gather.getField(), gather.getSourceAxis(),
          gather.getReductionAxis(), gather.getSourceBase(),
          gather.getSourceCount(), gather.getRepeat(),
          rewriter.getDenseI64ArrayAttr(partBases), gather.getAccess(),
          riscv_internal::leaf(
              rewriter, "scalar", "regular-repeat-scalar-load",
              "scalar.regular-repeat-load", "scalar.regular-repeat-load", 0, 0,
              0, 0, "none", "exact",
              {static_cast<int64_t>(gather.getSourceAxis()),
               static_cast<int64_t>(gather.getReductionAxis()),
               static_cast<int64_t>(gather.getSourceCount()),
               static_cast<int64_t>(gather.getRepeat())}));
      riscv_internal::copyOrigin(gather, scalarLoad);
      root.replaceAllUsesWith(scalarLoad.getResult());
      if (conversion)
        rewriter.eraseOp(conversion);
      rewriter.eraseOp(gather);
    }

    getOperation().walk([&](riscv::ConvertLayoutOp operation) {
      auto result = mlir::dyn_cast<riscv::ValueType>(operation.getResult().getType());
      auto kind = operation.getConversion().getKind();
      auto contiguous = kind == "register_to_lane"
          ? riscv_internal::contiguousInterleavedReadAccess(operation.getInput(), result)
          : std::optional<riscv::AccessAttr>();
      auto readType = kind == "local_load" || kind == "time_to_lane" || contiguous
                          ? result : operation.getInput().getType();
      if (!readType || (readType.getLayout().getCarrier() != "rvv" &&
                        readType.getLayout().getCarrier() != "scalar"))
        return;

      riscv::AccessAttr access;
      mlir::Value source = riscv_internal::stripRepresentationConversions(
          operation.getInput());
      if (contiguous) {
        access = *contiguous;
      } else if (auto extract = source.getDefiningOp<riscv::ExtractOp>()) {
        if (!riscv_internal::sourceField(extract.getInput()))
          return;
        access = extract.getAccess();
      } else if (auto field = source.getDefiningOp<riscv::FieldOp>()) {
        access = fieldAccess(builder, field, readType);
      } else {
        return;
      }
      if (access.getForm() != "unit" && access.getForm() != "strided" &&
          access.getForm() != "indexed" && access.getForm() != "segment")
        return;
      if (mlir::failed(verifyAccessCapability(operation, access))) {
        failed = true;
        return;
      }
      operation->setAttr("source_access", access);
    });
    getOperation().walk([&](riscv::Fold2Op operation) {
      auto field = riscv_internal::sourceField(operation.getInput());
      if (!field || field.getAccess().getMapping() != "natural" ||
          field.getAccess().getBitOffset() % 8 ||
          riscv_internal::logicalBitWidth(operation.getInput().getType()) != 16) {
        operation.emitError(
            "pair fold requires one byte-aligned natural i16 encoded field edge");
        failed = true;
        return;
      }
      operation.setAccessAttr(field.getAccess());
    });
    getOperation().walk([&](riscv::UpdateOp operation) {
      auto inputLayout = riscv_internal::layoutOf(operation.getInput().getType());
      if (!inputLayout || inputLayout.getCarrier() != "local")
        return;
      int64_t temporaryGroups = 0;
      for (mlir::Value value : operation->getOperands())
        if (auto layout = riscv_internal::layoutOf(value.getType());
            layout && layout.getCarrier() == "rvv")
          temporaryGroups = std::max(temporaryGroups,
                                    (layout.getLmulEighths() + 7) / 8);
      operation.setLeafAttr(riscv_internal::leaf(builder, "scalar", "state-update",
          "local.update", "local.update", 0, 0, temporaryGroups));
      operation->removeAttr("implementation");
    });
    llvm::SmallVector<riscv::LookupOp> entryLookups;
    getOperation().walk(
        [&](riscv::LookupOp operation) { entryLookups.push_back(operation); });
    for (riscv::LookupOp operation : entryLookups) {
      if (operation->hasAttr("weft.riscv.lookup_storage_offsets")) continue;
      auto table = mlir::dyn_cast<riscv::MemDescType>(
          operation.getTable().getType());
      riscv::LoadOp tableLoad;
      if (!table) {
        tableLoad = operation.getTable().getDefiningOp<riscv::LoadOp>();
        if (tableLoad)
          table = mlir::dyn_cast<riscv::MemDescType>(
              tableLoad.getRegion().getType());
      }
      if (tableLoad && riscv::readCrossesWrite(tableLoad, operation))
        continue;
      auto resultType =
          mlir::dyn_cast<riscv::ValueType>(operation.getResult().getType());
      auto plan = table && resultType
                      ? riscv_internal::analyzeIndexedEntryRelation(
                            operation.getIndices(), resultType, {}, {})
                      : std::optional<IndexedEntryLoadPlan>();
      if (!plan)
        continue;
      int64_t sourceAxis = 0;
      if (table.getAxisIds().size() == 1) {
        sourceAxis = table.getAxisIds()[0];
      } else if (table.getAxisIds().size() == 2 &&
                 table.getShape()[1] == plan->payloadExtent &&
                 table.getStrides()[0] == plan->entryStride &&
                 table.getStrides()[1] == 1) {
        sourceAxis = table.getAxisIds()[0];
      } else {
        continue;
      }
      mlir::Value source = tableLoad ? tableLoad.getRegion() : operation.getTable();
      int64_t alignment = riscv_internal::indexedEntrySourceAlignment(source);
      int64_t bitOffset = 0;
      if (auto field = tableLoad
                           ? tableLoad.getRegion().getDefiningOp<riscv::FieldOp>()
                           : operation.getTable().getDefiningOp<riscv::FieldOp>()) {
        auto facts = riscv_internal::fieldFacts(field);
        alignment = facts.alignment;
        bitOffset = facts.bitOffset;
      }
      mlir::Value fullIndices = operation.getIndices();
      rewriter.setInsertionPoint(operation);
      auto entryIndices =
          materializeEntryIndices(*plan, operation, resultType, rewriter);
      if (mlir::failed(entryIndices)) {
        failed = true;
        continue;
      }
      mlir::Type entryType = (*entryIndices).getType();
      if (!supportsIndexedEntryLoad(*plan, entryType, resultType, alignment,
                                    bitOffset)) {
        llvm::DenseSet<mlir::Operation *> visited;
        eraseDeadRegularIndexChain(*entryIndices, visited, rewriter);
        continue;
      }
      auto byteStride = entryByteStride(*plan, resultType);
      if (!byteStride) {
        operation.emitError(
            "indexed entry relation has no exact byte-address stride");
        failed = true;
        continue;
      }
      auto entryOffsets = materializeEntryByteOffsets(
          *entryIndices, *byteStride, operation, rewriter);
      if (mlir::failed(entryOffsets)) {
        failed = true;
        continue;
      }
      auto physicalEntryType = mlir::dyn_cast<riscv::ValueType>(entryType);
      const bool vectorEntries = physicalEntryType &&
                                 physicalEntryType.getLayout().getCarrier() ==
                                     "rvv";
      const IndexedEntryPhysicalChoice choice =
          selectIndexedEntryPhysicalChoice(builder, resultType, vectorEntries,
                                           source, *entryOffsets, *byteStride);
      auto entryLoad = riscv::RVVIndexedEntryLoadOp::create(rewriter,
          operation.getLoc(), resultType, source, *entryOffsets,
          sourceAxis, plan->payloadAxis,
          plan->payloadExtent,
          *byteStride, choice.access, choice.leaf);
      riscv_internal::copyOrigin(operation, entryLoad);
      operation.getResult().replaceAllUsesWith(entryLoad.getResult());
      rewriter.eraseOp(operation);
      if (tableLoad && !llvm::is_contained(deadTableLoads, tableLoad))
        deadTableLoads.push_back(tableLoad);
      llvm::DenseSet<mlir::Operation *> visited;
      eraseDeadRegularIndexChain(fullIndices, visited, rewriter);
    }

    getOperation().walk([&](riscv::LookupOp operation) {
      // An unmaterialized admitted table remains an addressable memory edge.
      // Explicit materialize carries cross-use lifetime, so its selected RVV
      // value is consumed by a register gather instead of being reconstructed
      // as an indexed memory access at every use.
      auto tableLoad = operation.getTable().getDefiningOp<riscv::LoadOp>();
      auto tableMaterialize =
          operation.getTable().getDefiningOp<riscv::MaterializeOp>();
      if (!tableLoad && tableMaterialize)
        tableLoad =
            tableMaterialize.getInput().getDefiningOp<riscv::LoadOp>();
      auto indexLayout = riscv_internal::layoutOf(operation.getIndices().getType());
      bool indexed = indexLayout && indexLayout.getCarrier() == "rvv";
      auto tableLayout = riscv_internal::layoutOf(operation.getTable().getType());
      auto resultLayout = riscv_internal::layoutOf(operation.getResult().getType());
      auto tableParts = tableLayout
                            ? riscv_internal::staticProduct(
                                  tableLayout.getTimeFactors().asArrayRef())
                            : std::optional<int64_t>();
      auto tableReplicas = tableLayout
                               ? riscv_internal::staticProduct(
                                     tableLayout.getReplicaFactors().asArrayRef())
                               : std::optional<int64_t>();
      bool registerTable =
          indexed && tableLayout && resultLayout &&
          tableLayout.getValidity() == "full" &&
          llvm::all_of(mlir::cast<riscv::ValueType>(operation.getTable().getType()).getShape().asArrayRef(),
                       [](int64_t extent) { return extent > 0; }) &&
          tableLayout.getCarrier() == "rvv" &&
          tableLayout.getSew() == resultLayout.getSew() &&
          tableLayout.getLmulEighths() == resultLayout.getLmulEighths() &&
          indexLayout.getSew() == resultLayout.getSew() &&
          indexLayout.getLmulEighths() == resultLayout.getLmulEighths() &&
          tableParts && *tableParts == 1 && tableReplicas &&
          *tableReplicas == 1;
      if (!registerTable && tableLoad) {
        if (riscv::readCrossesWrite(tableLoad, operation)) {
          // A consumer whose index is already available can save exactly its
          // demanded value at the original read. This preserves the snapshot
          // across the write without allocating the entire unobserved table.
          if (!tableMaterialize && tableLoad->getBlock() == operation->getBlock() &&
              riscv::hasContiguousDenseStorage(tableLoad.getRegion().getType())) {
            mlir::Value savedIndex = operation.getIndices();
            mlir::DominanceInfo dominance(getOperation());
            auto literal = savedIndex.getDefiningOp();
            bool available = dominance.properlyDominates(savedIndex, tableLoad) ||
                (literal && mlir::isa<riscv::ConstantOp, mlir::arith::ConstantOp>(literal));
            if (available) {
              mlir::OpBuilder::InsertionGuard guard(rewriter);
              rewriter.setInsertionPoint(tableLoad);
              if (!dominance.properlyDominates(savedIndex, tableLoad))
                savedIndex = rewriter.clone(*literal)->getResult(0);
              auto capture = riscv::LookupOp::create(rewriter, operation.getLoc(), operation.getResult().getType(),
                  tableLoad.getRegion(), savedIndex, operation.getBounds(),
                  makeAccess(builder, indexed ? "indexed" : "unit", "natural", 1),
                  riscv_internal::leaf(builder, indexed ? "rvv" : "scalar", "lookup",
                      indexed ? "rvv.vluxei" : "scalar.lookup", indexed ? "rvv.vluxei" : "scalar.lookup", 0, 0));
              riscv_internal::copyOrigin(operation, capture);
              if (mlir::failed(materializeLookupAddressWidth(capture, rewriter))) {
                failed = true;
                return;
              }
              capture->setAttr("weft.riscv.lookup_saved_read", builder.getUnitAttr());
              if (!llvm::is_contained(deadTableLoads, tableLoad)) deadTableLoads.push_back(tableLoad);
              rewriter.replaceOp(operation, capture.getResult());
              return;
            }
          }
          mlir::Value table = operation.getTable();
          mlir::Value snapshot = tableSnapshots.lookup(table);
          auto memory = tableLoad.getRegion().getType();
          // A dynamic/noncontiguous numerical load already owns a full Value
          // snapshot. Materialize that Value through the common local program
          // instead of treating its source View as a contiguous memcpy range.
          if (!snapshot && (memory.getShape().size() != 1 || memory.getShape()[0] <= 0 ||
                            memory.getStrides()[0] != 1)) {
            auto view = materializeLookupSnapshot(table, operation, rewriter);
            if (mlir::failed(view)) { failed = true; return; }
            snapshot = *view;
            tableSnapshots[table] = snapshot;
          }
          if (!snapshot) {
            auto encoding = mlir::cast<kernel::EncodingType>(memory.getEncoding());
            auto kernel = operation->getParentOfType<riscv::KernelOp>();
            const int64_t elementBytes = memory.getStorageBits() / 8;
            if (encoding.getKind() != "dense" || memory.getShape().size() != 1 ||
                memory.getShape()[0] <= 0 || memory.getStrides()[0] != 1 ||
                memory.getStorageBits() % 8 || elementBytes <= 0 ||
                memory.getElements() != 1 || memory.getInterleaveRows() != 0 ||
                memory.getShape()[0] >
                    kernel.getTarget().getMaxPrivateStackBytes() / elementBytes) {
              operation.emitError(
                  "interfering table read requires a target-bounded static contiguous dense snapshot");
              failed = true;
              return;
            }
            int64_t identity = 0;
            getOperation().walk([&](riscv::KernelOp owner) {
              for (int64_t alias : owner.getArgAliasSets())
                identity = std::max(identity, alias + 1);
            });
            getOperation().walk([&](riscv::LocalAllocOp allocation) {
              auto type = allocation.getResult().getType();
              identity = std::max({identity, type.getAliasSet() + 1,
                                   type.getBirthId() + 1});
            });
            int64_t owner =
                tableMaterialize ? tableMaterialize.getOwnerDomainId() : 0;
            if (!tableMaterialize)
              for (mlir::Operation *parent = tableLoad->getParentOp(); parent;
                   parent = parent->getParentOp()) {
                if (auto loop = mlir::dyn_cast<riscv::LoopOp>(parent)) {
                  owner = loop.getDomain().getType().getDomainId();
                  break;
                }
                if (auto level = parent->getAttrOfType<riscv::LevelAttr>(
                        "weft.riscv.level")) {
                  owner = level.getDomainId();
                  break;
                }
              }
            const int64_t birth =
                tableMaterialize ? tableMaterialize.getBirthId() : identity;
            const int64_t lifetime = tableMaterialize
                ? tableMaterialize.getLifetimeEndDomainId() : owner;
            const int64_t bytes = memory.getShape()[0] * elementBytes;
            auto empty = rewriter.getDenseI64ArrayAttr({});
            auto storageType = riscv::LocalType::get(
                &getContext(), rewriter.getIntegerType(8), empty, empty, bytes,
                memory.getAlignment(), identity, "pack", owner, birth,
                lifetime, "read-snapshot");
            auto descriptor = riscv::MemDescType::get(
                &getContext(), memory.getEncoding(), memory.getShape(),
                memory.getAxisIds(), memory.getStrides(),
                rewriter.getDenseI64ArrayAttr({0}), memory.getAlignment(),
                "local", "read", identity, memory.getLayoutIdentity(),
                memory.getStorageBits(), 1, 0);
            mlir::OpBuilder::InsertionGuard guard(rewriter);
            rewriter.setInsertionPoint(tableLoad);
            auto byteCount = mlir::arith::ConstantIndexOp::create(rewriter,
                tableLoad.getLoc(), bytes);
            auto allocation = riscv::LocalAllocOp::create(rewriter,
                tableLoad.getLoc(), storageType, byteCount);
            auto copied = riscv::DenseSnapshotOp::create(rewriter,
                tableLoad.getLoc(), descriptor, tableLoad.getRegion(),
                allocation.getResult(),
                riscv_internal::readSnapshotLeaf(rewriter, kernel.getTarget(), bytes));
            riscv_internal::copyOrigin(tableLoad, allocation);
            riscv_internal::copyOrigin(tableLoad, copied);
            snapshot = copied.getResult();
            tableSnapshots[table] = snapshot;
          }
          operation->setOperand(0, snapshot);
        } else {
          operation->setOperand(0, tableLoad.getRegion());
        }
        if (!llvm::is_contained(deadTableLoads, tableLoad))
          deadTableLoads.push_back(tableLoad);
        if (tableMaterialize &&
            !llvm::is_contained(deadTableMaterializations,
                                tableMaterialize))
          deadTableMaterializations.push_back(tableMaterialize);
      }
      if (registerTable) {
        auto tableType = mlir::cast<riscv::ValueType>(operation.getTable().getType());
        auto resultType = mlir::cast<riscv::ValueType>(operation.getResult().getType());
        const auto completeVector = [](riscv::ValueType type) {
          auto layout = type.getLayout();
          return type.getShape().size() == 1 && type.getShape()[0] > 0 &&
                 layout.getValidity() == "full" &&
                 layout.getTimeFactors()[0] == 1 &&
                 layout.getLaneFactors()[0] == type.getShape()[0] &&
                 layout.getReplicaFactors()[0] == 1 &&
                 layout.getFragmentFactors()[0] == 1 &&
                 layout.getLocalFactors()[0] == 1;
        };
        auto base = contiguousIndexBase(operation.getIndices(), resultType);
        if (completeVector(tableType) && completeVector(resultType) &&
            tableType.getAxisIds() == resultType.getAxisIds() && base &&
            tableType.getShape()[0] % resultType.getShape()[0] == 0 &&
            *base % resultType.getShape()[0] == 0 &&
            *base <= tableType.getShape()[0] - resultType.getShape()[0]) {
          rewriter.setInsertionPoint(operation);
          auto slice = riscv::RVVIssueSliceOp::create(rewriter,
              operation.getLoc(), resultType, operation.getTable(),
              rewriter.getDenseI64ArrayAttr({0}),
              rewriter.getDenseI64ArrayAttr({*base}),
              riscv_internal::leaf(
                  rewriter, "transfer", "issue-slice", "rvv.issue-slice",
                  "rvv.issue-slice", tableLayout.getRegisterGroups(),
                  resultLayout.getRegisterGroups(),
                  tableLayout.getRegisterGroups(), 0, "none", "exact"));
          riscv_internal::copyOrigin(operation, slice);
          rewriter.replaceOp(operation, slice.getResult());
          return;
        }
        operation.setAccessAttr(makeAccess(builder, "register", "natural", 1));
        operation.setLeafAttr(riscv_internal::leaf(
            builder, "rvv", "lookup", "rvv.vrgather", "rvv.vrgather", 0,
            0));
        return;
      }
      if (auto type = mlir::dyn_cast<riscv::ValueType>(operation.getTable().getType())) {
        mlir::Value table = operation.getTable();
        mlir::Value snapshot = tableSnapshots.lookup(table);
        if (!snapshot) {
          auto kernel = operation->getParentOfType<riscv::KernelOp>();
          auto elements = riscv_internal::staticProduct(type.getShape().asArrayRef());
          const unsigned bytes = std::max(1u, (riscv_internal::logicalBitWidth(type) + 7) / 8);
          if (!elements || *elements <= 0 || type.getLayout().getValidity() != "full" ||
              *elements > kernel.getTarget().getMaxPrivateStackBytes() / bytes) {
            operation.emitError("numeric lookup requires a complete target-bounded snapshot");
            failed = true;
            return;
          }
          auto view = materializeLookupSnapshot(table, operation, rewriter);
          if (mlir::failed(view)) { failed = true; return; }
          snapshot = *view;
          tableSnapshots[table] = snapshot;
        }
        operation.getTableMutable().assign(snapshot);
      }
      if (riscv::isContiguousRecordField(operation.getTable())) {
        rewriter.setInsertionPoint(operation);
        auto zero = mlir::arith::ConstantIndexOp::create(rewriter, operation.getLoc(), 0);
        auto view = riscv::FieldViewOp::create(
            rewriter, operation.getLoc(), operation.getTable().getType(),
            operation.getTable(), zero);
        riscv_internal::copyOrigin(operation, view);
        operation.getTableMutable().assign(view.getResult());
      }
      if (mlir::failed(materializeLookupStorageOffsets(operation, rewriter))) { failed = true; return; }
      if (mlir::failed(materializeLookupAddressWidth(operation, rewriter))) { failed = true; return; }
      llvm::StringRef form = indexed ? "indexed" : "unit";
      if (indexed &&
          !operation->getParentOfType<riscv::KernelOp>()
               .getTarget()
               .getHasIndexedMemory()) {
        operation.emitError(
            "vector lookup requires indexed memory unsupported by the target profile");
        failed = true;
        return;
      }
      operation.setAccessAttr(makeAccess(builder, form, "natural", 1));
      operation.setLeafAttr(riscv_internal::leaf(
          builder, indexed ? "rvv" : "scalar", "lookup",
          indexed ? "rvv.vluxei" : "scalar.lookup",
          indexed ? "rvv.vluxei" : "scalar.lookup", 0, 0));
    });
    for (riscv::MaterializeOp materialize : deadTableMaterializations)
      if (materialize && materialize.getResult().use_empty())
        materialize.erase();
    for (riscv::LoadOp load : deadTableLoads)
      if (load && load.getResult().use_empty())
        load.erase();

    // A complete encoded field can feed an outer vector consumer while a
    // nested Level projects the same bytes to scalar consumers.  Place one
    // typed local representation at their common dominating Level and make
    // each child projection a real local_load.  The relation is proved from
    // field identity, logical domain, point geometry, and one repeated decode;
    // terminal emission does not reconstruct it.
    materializeCrossLevelEncodedSupplies(getOperation(), rewriter);

    // A byte-aligned encoded scalar with several consumers is one physical
    // supply, not one reload per consumer.  Materialize it at its defining
    // point so all representation conversions and pointwise users share the
    // same SSA value.  This is deliberately limited to one block and one Level;
    // cross-block placement requires a dominance/LCA lifetime decision.
    llvm::SmallVector<mlir::Value> scalarShareCandidates;
    getOperation().walk([&](mlir::Operation *operation) {
      for (mlir::Value result : operation->getResults())
        if (needsScalarEncodedShare(result))
          scalarShareCandidates.push_back(result);
    });
    for (mlir::Value value : scalarShareCandidates) {
      mlir::Operation *definition = value.getDefiningOp();
      if (!definition || !definition->getBlock() ||
          !needsScalarEncodedShare(value))
        continue;
      rewriter.setInsertionPointAfter(definition);
      auto shared = riscv::RegisterMaterializeOp::create(rewriter,
          definition->getLoc(), value.getType(), value, -1, -1, -1,
          "physical-share");
      riscv_internal::copyOrigin(definition, shared);
      value.replaceAllUsesExcept(shared.getResult(), shared.getOperation());
    }

    // Memory materialization can replace the source of an existing pure
    // representation conversion with exactly the representation it requested.
    // Close that edge in the same pass so the verifier never observes an
    // identity conversion between the memory decision and the following
    // layout canonicalization pass.
    llvm::SmallVector<riscv::ConvertLayoutOp> identityConversions;
    getOperation().walk([&](riscv::ConvertLayoutOp conversion) {
      if (conversion.getConversion().getEffect() == "pure" &&
          conversion.getInput().getType() == conversion.getResult().getType())
        identityConversions.push_back(conversion);
    });
    for (riscv::ConvertLayoutOp conversion : identityConversions) {
      conversion.getResult().replaceAllUsesWith(conversion.getInput());
      rewriter.eraseOp(conversion);
    }
    getOperation().walk([&](mlir::Operation *operation) {
      if (!mlir::isa<riscv::DotOp, riscv::ContractOp,
                     riscv::OuterContractOp>(operation))
        return;
      auto result =
          mlir::dyn_cast<riscv::ValueType>(operation->getResult(0).getType());
      int64_t laneAxis = 0;
      if (result) {
        for (auto [axis, factor] :
             llvm::zip(result.getAxisIds().asArrayRef(),
                       result.getLayout().getLaneFactors().asArrayRef()))
          if (factor > 1) {
            laneAxis = axis;
            break;
          }
      }
      if (!laneAxis)
        if (auto over =
                operation->getAttrOfType<mlir::DenseI64ArrayAttr>("over");
            over && !over.empty())
          laneAxis = over.asArrayRef().front();
      if (!laneAxis) {
        operation->emitError(
            "scalar contraction has no reduction axis for lane-memory planning");
        failed = true;
        return;
      }
      auto hasAxis = [&](mlir::Value value, int64_t axis) {
        return axis && llvm::is_contained(
                           riscv_internal::logicalAxes(value.getType()), axis);
      };
      unsigned operandIndex =
          hasAxis(operation->getOperand(1), laneAxis) ? 1 : 0;
      if (!laneAxis) {
        auto lhsLayout =
            riscv_internal::layoutOf(operation->getOperand(0).getType());
        auto rhsLayout =
            riscv_internal::layoutOf(operation->getOperand(1).getType());
        if (rhsLayout && rhsLayout.getCarrier() == "rvv" &&
            (!lhsLayout || lhsLayout.getCarrier() != "rvv"))
          operandIndex = 1;
      }
      operation->setAttr("lane_operand",
                         builder.getStringAttr(operandIndex ? "rhs" : "lhs"));
      riscv::AccessAttr access = riscv_internal::queryContractionSupply(
          operation->getOperand(operandIndex)).access;
      if (!access) {
        mlir::Value lane = operation->getOperand(operandIndex);
        auto layout = riscv_internal::layoutOf(
            lane.getType());
        auto scalar = mlir::dyn_cast<riscv::ValueType>(lane.getType());
        auto selected = operation->getAttrOfType<riscv::ImplementationAttr>("implementation");
        bool scalarRegister = scalar && layout.getCarrier() == "scalar" &&
            layout.getValidity() == "full" && selected &&
            (selected.getEngine() == "scalar" || selected.getEngine() == "rvv") &&
            mlir::isa<mlir::IntegerType, mlir::FloatType>(scalar.getElementType()) &&
            !riscv::fieldReadProjection(lane);
        if (scalarRegister)
          for (auto [axis, extent] : llvm::enumerate(scalar.getShape().asArrayRef()))
            scalarRegister &= extent > 0 && layout.getLaneFactors()[axis] == 1 &&
                layout.getFragmentFactors()[axis] == 1 && layout.getLocalFactors()[axis] == 1 &&
                riscv_internal::staticProduct({layout.getTimeFactors()[axis],
                    layout.getReplicaFactors()[axis]}) == extent;
        if (layout && (layout.getCarrier() == "rvv" || scalarRegister)) {
          operation->setAttr("lane_memory_form",
                             builder.getStringAttr("register"));
          return;
        }
        operation->emitError(
            "selected contraction lane operand has neither memory access nor register representation")
            << "; lane=" << operation->getOperand(operandIndex).getType()
            << "; producer="
            << (operation->getOperand(operandIndex).getDefiningOp()
                    ? operation->getOperand(operandIndex).getDefiningOp()->getName().getStringRef()
                    : llvm::StringRef("block argument"));
        failed = true;
        return;
      }
      if (mlir::failed(verifyAccessCapability(operation, access))) {
        failed = true;
        return;
      }
      operation->setAttr("lane_memory_form",
                         builder.getStringAttr(access.getForm()));
    });
    failed |= mlir::failed(materializeLocalEntrySources(getOperation(), rewriter));
    if (!failed)
      selectScalarEntrySupplies(getOperation(), rewriter);
    if (failed)
      signalPassFailure();
  }

private:
  Option<bool> nestedDomainOnly{*this, "nested-only", llvm::cl::init(false),
      llvm::cl::desc("Plan only nested-domain memory after Level materialization")};
};

} // namespace

std::unique_ptr<mlir::Pass> weft::createPlanRISCVMemoryPass() {
  return std::make_unique<PlanRISCVMemoryPass>();
}

std::unique_ptr<mlir::Pass> weft::createPlanRISCVNestedMemoryPass() {
  return std::make_unique<PlanRISCVMemoryPass>(true);
}

std::unique_ptr<mlir::Pass> weft::createSelectRISCVMemoryByteProjectionsPass() {
  return std::make_unique<SelectRISCVMemoryByteProjectionsPass>();
}
