#include "Weft/Dialect/RISCV/IR/FMAIssue.h"
#include "Weft/Dialect/RISCV/IR/DenseBounds.h"
#include "Weft/Dialect/RISCV/IR/Layout.h"
#include "Verification.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "llvm/ADT/DenseSet.h"

using namespace mlir;
using namespace weft::riscv;

namespace {
Type element(Type type) {
  if (auto value = dyn_cast<ValueType>(type)) return value.getElementType();
  return type;
}

bool embeds(ValueType input, ValueType result) {
  for (auto [axis, size] : llvm::zip(input.getAxisIds().asArrayRef(),
                                   input.getShape().asArrayRef())) {
    auto found = llvm::find(result.getAxisIds().asArrayRef(), axis);
    if (found == result.getAxisIds().asArrayRef().end() || size <= 0 ||
        size != result.getShape()[found - result.getAxisIds().asArrayRef().begin()])
      return false;
  }
  return true;
}

std::optional<int64_t> project(ValueType input, ValueType result,
                               int64_t part, bool scalar) {
  auto source = RegisterCoordinates::get(input.getLayout());
  auto destination = RegisterCoordinates::get(result.getLayout());
  if (!source || !destination || (scalar && source->lanes() != 1) ||
      (!scalar && source->lanes() != destination->lanes())) return std::nullopt;
  std::optional<int64_t> selected;
  for (int64_t lane = 0; lane < destination->lanes(); ++lane) {
    auto point = destination->logical(part, lane);
    if (!point) return std::nullopt;
    SmallVector<int64_t> coordinates;
    for (int64_t axis : input.getAxisIds().asArrayRef()) {
      auto found = llvm::find(result.getAxisIds().asArrayRef(), axis);
      if (found == result.getAxisIds().asArrayRef().end()) return std::nullopt;
      coordinates.push_back((*point)[found - result.getAxisIds().asArrayRef().begin()]);
    }
    auto location = source->locate(coordinates);
    if (!location || location->lane != (scalar ? 0 : lane) ||
        (selected && *selected != location->part)) return std::nullopt;
    selected = location->part;
  }
  return selected;
}

bool groupFits(const FMAIssueGeometry &geometry, int64_t begin, int64_t end,
               int64_t budget) {
  if (begin < 0 || end <= begin || end > geometry.parts()) return false;
  llvm::DenseSet<int64_t> vectors, multipliers;
  for (int64_t part = begin; part < end; ++part) {
    vectors.insert(geometry.vectorParts[part]);
    multipliers.insert(geometry.multiplierParts[part]);
  }
  // The issue boundary has tied read/write outputs. GCC counts each twice.
  // Input FMA values remain ordinary intrinsic operands, not hidden asm loads.
  int64_t operands = 2 * (end - begin);
  int64_t groups = (end - begin) * geometry.outputGroups +
      (vectors.size() + (geometry.scalar ? 0 : multipliers.size())) * geometry.inputGroups;
  return operands <= 30 && groups <= budget;
}
} // namespace

std::optional<FMAIssueGeometry> FMAIssueGeometry::get(
    ValueType vector, Type multiplier, ValueType result) {
  auto other = dyn_cast<ValueType>(multiplier);
  auto output = RegisterCoordinates::get(result.getLayout());
  if (!output || output->parts() < 1 || output->parts() > 16 ||
      result.getLayout().getCarrier() != "rvv" ||
      vector.getLayout().getCarrier() != "rvv" || !embeds(vector, result) ||
      (other && (!embeds(other, result) ||
                 (other.getLayout().getCarrier() != "rvv" &&
                  other.getLayout().getCarrier() != "scalar")))) return std::nullopt;
  FMAIssueGeometry geometry;
  geometry.scalar = !other || other.getLayout().getCarrier() == "scalar";
  Type input = vector.getElementType(), product = result.getElementType();
  geometry.widening = input.isF16() && product.isF32();
  if (element(multiplier) != input ||
      (!geometry.widening && (input != product || (!product.isF32() && !product.isF64()))))
    return std::nullopt;
  int64_t width = vector.getLayout().getLmulEighths();
  if (width * (geometry.widening ? 2 : 1) != result.getLayout().getLmulEighths() ||
      (!geometry.scalar && other.getLayout().getLmulEighths() != width)) return std::nullopt;
  // Every output coordinate is supplied by an input. No implicit replication
  // over an axis absent from both operands is permitted by this local op.
  for (int64_t axis : result.getAxisIds().asArrayRef())
    if (!llvm::is_contained(vector.getAxisIds().asArrayRef(), axis) &&
        (!other || !llvm::is_contained(other.getAxisIds().asArrayRef(), axis))) return std::nullopt;
  geometry.lanes = output->lanes();
  if (geometry.lanes != result.getLayout().getVl() || geometry.lanes <= 1)
    return std::nullopt;
  geometry.inputGroups = (width + 7) / 8;
  geometry.outputGroups = (result.getLayout().getLmulEighths() + 7) / 8;
  for (int64_t part = 0; part < output->parts(); ++part) {
    auto first = project(vector, result, part, false);
    auto second = other ? project(other, result, part, geometry.scalar)
                        : std::optional<int64_t>(0);
    if (!first || !second) return std::nullopt;
    geometry.vectorParts.push_back(*first);
    geometry.multiplierParts.push_back(*second);
  }
  return geometry;
}

StringRef FMAIssueGeometry::instruction() const {
  if (widening) return scalar ? "rvv.issue-vfwmacc.vf" : "rvv.issue-vfwmacc.vv";
  return scalar ? "rvv.issue-vfmacc.vf" : "rvv.issue-vfmacc.vv";
}

bool weft::riscv::canReuseFMAAccumulator(Operation *operation, Value accumulator) {
  if (!hasUniqueRegisterUse(accumulator)) return false;
  // A same-block representation bridge can still alias a captured value.
  // Mutating that outer binding would change the next loop iteration's seed.
  llvm::DenseSet<Value> visited;
  while (Value source = registerAliasSource(accumulator)) {
    if (!visited.insert(accumulator).second || visited.size() > 128) return false;
    accumulator = source;
  }
  if (auto argument = dyn_cast<BlockArgument>(accumulator))
    return argument.getOwner() == operation->getBlock();
  auto definition = accumulator.getDefiningOp();
  return definition && definition->getBlock() == operation->getBlock();
}

int64_t weft::riscv::fmaIssueCopyGroups(RVVFMAIssueOp operation) {
  return operation.getAccumulatorPolicy() == "reuse" ? 0 :
      operation.getResult().getType().getLayout().getRegisterGroups();
}

std::optional<SmallVector<int64_t>> weft::riscv::selectFMAIssueGroups(
    const FMAIssueGeometry &geometry, int64_t budget) {
  SmallVector<int64_t> ends;
  for (int64_t begin = 0; begin < geometry.parts();) {
    int64_t end = begin;
    while (end < geometry.parts() && groupFits(geometry, begin, end + 1, budget)) ++end;
    if (end == begin) return std::nullopt;
    ends.push_back(end);
    begin = end;
  }
  return ends;
}

bool weft::riscv::legalFMAIssueGroups(const FMAIssueGeometry &geometry,
                                     ArrayRef<int64_t> ends, int64_t budget) {
  int64_t begin = 0;
  for (int64_t end : ends) {
    if (!groupFits(geometry, begin, end, budget)) return false;
    begin = end;
  }
  return !ends.empty() && begin == geometry.parts();
}

StringRef weft::riscv::pointwiseFMAInstruction(Type lhs, Type rhs, Type result, StringRef kind,
                                            bool overwriteLHS) {
  if (kind != "add" && kind != "subtract_product" && kind != "subtract_accumulator") return "";
  auto select = [&](StringRef add, StringRef subtractProduct, StringRef subtractAccumulator) {
    return kind == "add" ? add : kind == "subtract_product" ? subtractProduct : subtractAccumulator;
  };
  if (result.isF32() || result.isF64())
    return lhs == result && rhs == result ? "scalar.fma" : "";
  auto value = dyn_cast<ValueType>(result);
  if (!value || (!value.getElementType().isF32() && !value.getElementType().isF64()) ||
      value.getLayout().getCarrier() != "rvv" ||
      (value.getLayout().getValidity() != "full" && value.getLayout().getValidity() != "tail") || lhs != result)
    return "";
  if (overwriteLHS)
    return kind == "add" && rhs == value.getElementType() ? "rvv.vfmadd.vf" : "";
  if (rhs == result) return select("rvv.vfmacc.vv", "rvv.vfnmsac.vv", "rvv.vfmsac.vv");
  if (auto parts = dyn_cast<ValueType>(rhs);
      parts && parts.getLayout().getCarrier() == "rvv") {
    auto geometry = FMAIssueGeometry::get(value, parts, value);
    if (geometry && !geometry->scalar && !geometry->widening)
      return select("rvv.vfmacc.row.vv", "rvv.vfnmsac.row.vv", "rvv.vfmsac.row.vv");
  }
  if (auto scalar = dyn_cast<ValueType>(rhs);
      scalar && scalar.getLayout().getCarrier() == "scalar") {
    auto geometry = FMAIssueGeometry::get(value, scalar, value);
    if (geometry && geometry->scalar && !geometry->widening)
      return select("rvv.vfmacc.row.vf", "rvv.vfnmsac.row.vf", "rvv.vfmsac.row.vf");
  }
  return rhs == value.getElementType()
      ? select("rvv.vfmacc.vf", "rvv.vfnmsac.vf", "rvv.vfmsac.vf") : "";
}

std::optional<SmallVector<std::pair<int64_t, int64_t>>>
weft::riscv::integerMACRowParts(ValueType vector, ValueType multiplier, ValueType result) {
  if (!vector || !multiplier || !result) return std::nullopt;
  auto integer = dyn_cast<IntegerType>(result.getElementType());
  auto output = RegisterCoordinates::get(result.getLayout());
  if (!integer || integer.isSignless() || integer.getWidth() < 8 || integer.getWidth() > 64 ||
      vector.getElementType() != integer || multiplier.getElementType() != integer ||
      vector.getLayout().getCarrier() != "rvv" || multiplier.getLayout().getCarrier() != "scalar" ||
      result.getLayout().getCarrier() != "rvv" || !embeds(vector, result) || !embeds(multiplier, result) ||
      vector.getLayout().getSew() != result.getLayout().getSew() ||
      vector.getLayout().getLmulEighths() != result.getLayout().getLmulEighths() ||
      !output || output->parts() < 1 || output->parts() > 64 ||
      output->lanes() != result.getLayout().getVl()) return std::nullopt;
  for (int64_t axis : result.getAxisIds().asArrayRef())
    if (!llvm::is_contained(vector.getAxisIds().asArrayRef(), axis) &&
        !llvm::is_contained(multiplier.getAxisIds().asArrayRef(), axis)) return std::nullopt;
  SmallVector<std::pair<int64_t, int64_t>> parts;
  for (int64_t part = 0; part < output->parts(); ++part) {
    auto first = project(vector, result, part, false);
    auto second = project(multiplier, result, part, true);
    if (!first || !second) return std::nullopt;
    parts.emplace_back(*first, *second);
  }
  return parts;
}

StringRef weft::riscv::pointwiseIntegerMACInstruction(TargetAttr target, ValueType lhs,
                                                     Type rhs, ValueType type) {
  if (!target || !lhs || !type) return "";
  auto element = dyn_cast<IntegerType>(type.getElementType());
  auto layout = type.getLayout();
  if (!element || element.isSignless() || element.getWidth() < 8 ||
      layout.getCarrier() != "rvv" ||
      layout.getSew() != element.getWidth() ||
      (layout.getValidity() != "full" && layout.getValidity() != "tail") ||
      !supportsRVVLayout(target, layout)) return "";
  if (lhs == type && rhs == element) return "rvv.vmacc.vx";
  if (lhs == type && rhs == type) return "rvv.vmacc.vv";
  auto multiplier = dyn_cast<ValueType>(rhs);
  if (integerMACRowParts(lhs, multiplier, type) && supportsRVVLayout(target, lhs.getLayout()))
    return "rvv.vmacc.row.vx";
  if (rhs == lhs.getElementType() && layout.getValidity() == "full" &&
      supportsRVVWidenBinary(target, lhs, lhs, type))
    return element.isUnsigned() ? "rvv.vwmaccu.vx" : "rvv.vwmacc.vx";
  if (layout.getValidity() == "full" &&
      supportsRVVWidenBinary(target, lhs, multiplier, type))
    return element.isUnsigned() ? "rvv.vwmaccu.vv" : "rvv.vwmacc.vv";
  auto left = dyn_cast<IntegerType>(lhs.getElementType());
  auto right = multiplier ? dyn_cast<IntegerType>(multiplier.getElementType()) : IntegerType();
  if (left && right && !left.isSignless() && !right.isSignless() && element.isSigned() &&
      left.getSignedness() != right.getSignedness() &&
      lhs.getShape() == multiplier.getShape() && lhs.getAxisIds() == multiplier.getAxisIds() &&
      lhs.getLayout() == multiplier.getLayout() && layout.getValidity() == "full" &&
      left.getWidth() <= lhs.getLayout().getSew() && right.getWidth() <= lhs.getLayout().getSew()) {
    auto carrier = ValueType::get(type.getContext(),
        IntegerType::get(type.getContext(), lhs.getLayout().getSew(), IntegerType::Signed),
        lhs.getShape(), lhs.getAxisIds(), lhs.getLayout());
    if (supportsRVVWidenBinary(target, carrier, carrier, type))
      return left.isSigned() ? "rvv.vwmaccsu.vv" : "rvv.vwmaccsu.vv.swap";
  }
  return "";
}

LogicalResult RVVIntegerMACOp::verify() {
  auto type = getResult().getType();
  auto kernel = (*this)->getParentOfType<KernelOp>();
  auto instruction = kernel ? pointwiseIntegerMACInstruction(kernel.getTarget(),
      getVector().getType(), getMultiplier().getType(), type) : StringRef();
  if (instruction.empty() || getAccumulator().getType() != type)
    return emitOpError("integer MAC requires matching coordinates and its selected modular or widening precision");
  auto leaf = getLeaf();
  StringRef selected = leaf.getInstruction();
  bool allowed = selected == instruction ||
      (instruction == "rvv.vmacc.vx" && selected == "rvv.vnmsac.vx");
  if (!allowed ||
      !detail::exactLeaf(leaf, "rvv", "integer-mac", selected, "none", "exact") ||
      leaf.getTemporaryGroups() || leaf.getFragmentGroups() || leaf.getLocalBytes() ||
      !leaf.getParameters().empty())
    return emitOpError("integer MAC requires its exact typed arithmetic leaf");
  return success();
}

LogicalResult FMAOp::verify() {
  auto instruction = pointwiseFMAInstruction(getLhs().getType(), getRhs().getType(),
                                            getResult().getType(), getKind(),
                                            getLeaf().getInstruction() == "rvv.vfmadd.vf");
  auto kernel = (*this)->getParentOfType<KernelOp>();
  if (!kernel || instruction.empty() || getAccumulator().getType() != getResult().getType())
    return emitOpError("pointwise FMA requires equal floating precision and a closed scalar or RVV carrier");
  auto value = dyn_cast<ValueType>(getResult().getType());
  if (value && !supportsRVVLayout(kernel.getTarget(), value.getLayout()))
    return emitOpError("pointwise FMA has an unsupported SEW/LMUL carrier");
  auto leaf = getLeaf();
  if (!detail::exactLeaf(leaf, value ? "rvv" : "scalar", "fma", instruction, "none", value ? "exact" : "agnostic") ||
      leaf.getTemporaryGroups() || leaf.getFragmentGroups() || leaf.getLocalBytes() ||
      !leaf.getParameters().empty())
    return emitOpError("pointwise FMA requires its exact numeric leaf without hidden work");
  return success();
}

LogicalResult RVVFMAIssueOp::verify() {
  auto kernel = (*this)->getParentOfType<KernelOp>();
  auto type = getResult().getType();
  auto geometry = FMAIssueGeometry::get(getVector().getType(), getMultiplier().getType(), type);
  if (!kernel || !geometry || getAccumulator().getType() != type ||
      getLengths().size() != size_t(geometry->parts()))
    return emitOpError("FMA issue requires one closed numeric coordinate mapping and one VL per output part");
  for (Value operand : getOperands())
    if (auto value = dyn_cast<ValueType>(operand.getType());
        value && value.getLayout().getCarrier() == "rvv" &&
        !supportsRVVLayout(kernel.getTarget(), value.getLayout()))
      return emitOpError("FMA issue has an unsupported numeric SEW/LMUL carrier");
  if (geometry->widening && !kernel.getTarget().getHasWideningFloat())
    return emitOpError("FMA issue requires target floating widening support");
  bool reuse = getAccumulatorPolicy() == "reuse";
  if ((!reuse && getAccumulatorPolicy() != "copy") ||
      (reuse && !canReuseFMAAccumulator(*this, getAccumulator())))
    return emitOpError("FMA accumulator reuse requires a unique same-block final use");
  if (!legalFMAIssueGroups(*geometry, getGroupEnds(), kernel.getTarget().getVectorRegisters()))
    return emitOpError("FMA issue groups exceed the register or assembly operand budget");
  if (getTail() != "agnostic" && getTail() != "undisturbed")
    return emitOpError("FMA issue requires an explicit lane-tail policy");
  for (Value length : getLengths()) {
    auto bounds = denseIndexBoundsAt(length, *this);
    if (bounds.upper > uint64_t(geometry->lanes))
      return emitOpError("FMA issue VL must be proven within its numeric carrier");
    if (getTail() == "agnostic") {
      auto constant = getConstantIntValue(length);
      auto layout = getVector().getType().getLayout();
      if (!constant || *constant != geometry->lanes || geometry->lanes !=
          kernel.getTarget().getVlenBits() * layout.getLmulEighths() / (8 * layout.getSew()))
        return emitOpError("agnostic FMA issue requires a constant complete target vector group");
    }
  }
  auto leaf = getLeaf();
  if (!detail::exactLeaf(leaf, "rvv", "fma-issue", geometry->instruction(), "none", getTail()) ||
      leaf.getTemporaryGroups() != fmaIssueCopyGroups(*this) ||
      leaf.getFragmentGroups() || leaf.getLocalBytes() || !leaf.getParameters().empty())
    return emitOpError("FMA issue lost its exact numeric instruction or accumulator-copy resource contract");
  return success();
}
