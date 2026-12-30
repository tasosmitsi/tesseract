# Views, layouts and padding policies

How a tensor's buffer, its layout and the views on it fit together, and what to
write when you add a view, a layout or a padding policy. All shapes, strides and
offsets here are compile-time constants.

## The pieces

Paths are relative to `core/include/`.

| Piece | Code | Job |
|-------|------|-----|
| Tensor | `fused/fused_tensor.h`, `fused_matrix.h`, `fused_vector.h` | Owns the buffer |
| Padding policy | `fused/padding_policies/` | Decides the buffer's physical shape |
| Layout | `fused/layouts/` | Maps logical coordinates to an offset in the buffer, and back |
| View | `fused/views/strided_view_base.h`, plus one file per view | A source and a layout. Reads elements, owns none |

## Two class trees

```
BaseExpr<D>                                  anything that can be evaluated
├── FusedTensorND<T, Dims...>                owns the buffer
│   └── FusedMatrix<T, R, C>
│       └── FusedVector<T, N>                an [N,1] matrix
├── StridedViewBase<D, Source, Layout>       code shared by every view
│   ├── MultiSliceView<Src, Slices...>       SlicedLayout<Src::Layout, Slices...>
│   ├── SubVectorView<Vec, Offset, Len>      SlicedLayout<Vec::Layout, one Slice>
│   ├── SqueezeView<Src, Axes...>            SqueezedLayout<Src::Layout, Axes...>
│   ├── PermutedViewConstExpr<Src, Perm...>  PermutedLayout<Src::Layout, Perm...>
│   └── DiagonalView<Mat>                    DiagonalLayout<Mat::Layout>
└── BinaryExpr, ScalarExprLHS/RHS, FmaExpr   lazy arithmetic nodes

LayoutBase<D, N>                             the shape and logical index math
└── StridedLayoutBase<D, N>                  strides and Base, maps both ways
    ├── StridedLayout<PadPolicy>             a tensor's layout, where every chain starts
    ├── SlicedLayout<Src, Slices...>         narrows axes, moves Base to the slice start
    ├── SqueezedLayout<Src, Axes...>         drops axes of extent 1
    ├── PermutedLayout<Src, Perm...>         reorders axes
    └── DiagonalLayout<Src>                  [N,N] to [N,1], stride Strides[0] + Strides[1]
```

StridedLayout and the adapters are siblings: same base, same four values. StridedLayout computes them from a padding policy, an adapter from another layout.

Both trees use CRTP. Each base class takes the derived class as a template
argument, so it can call into it at compile time and none of these classes
needs a virtual function. The expression tree has objects, and `BaseExpr` gets
to the derived one with a `static_cast` of `*this`. The layout tree has none. A
layout is a type with static members only, so `LayoutBase` reads
`Derived::LogicalDims` and has nothing to cast.

The trees meet in the right-hand column of the views. A view names its layout
as an adapter over its source's layout, so when you stack views, you stack
layouts.

## Inside a tensor

```
FusedTensorND<double, 2, 3, 5>                  AVX: 4 doubles per register
│
├── AccessPolicy = DenseAccess<double, SimdPaddingPolicy, StaticStorage, 2, 3, 5>
│   ├── PadPolicy  SimdPaddingPolicy<double, 2, 3, 5>
│   │                LogicalDims  [2,3,5]
│   │                PhysicalDims [2,3,8]       last axis rounded up to a multiple of 4
│   └── data_      StaticStorage<double, 48>    the buffer, 2·3·8 doubles
│
└── Layout = StridedLayout<PadPolicy>
                     Strides [24,8,1]           computed from PhysicalDims
                     Base    0
```

The padding is there for SIMD. Rounding each row up to a multiple of the register
width puts every row on an aligned address, so the kernels can use aligned loads.
The tensor's layout turns `PhysicalDims` into strides, and from that point on
everything works from strides.

## A view on a view

Plane 1 of that tensor, as a 3×5 matrix:

```cpp
using T3    = FusedTensorND<double, 2, 3, 5>;
using Plane = MultiSliceView<T3, Slice<0, 1, 1>>;   // [1,3,5]
using Flat  = SqueezeView<Plane, 0>;                // [3,5]

T3 t;
Plane p(t);
Flat q(p);
```

```
     source is a view,            source is a tensor,
     so q keeps a copy            so Plane keeps a reference
   q ─────────────────────► Plane ─────────────────────► t
   SqueezeView              MultiSliceView               FusedTensorND, owns the buffer
   │                        │                            │
   SqueezedLayout ───on───► SlicedLayout ──────on──────► StridedLayout
     dims    [3,5]            dims    [1,3,5]              dims    [2,3,5]
     strides [8,1]            strides [24,8,1]             strides [24,8,1]
     Base    24               Base    24                   Base    0
```

`q(2,4)` reads offset 24 + 2·8 + 4·1 = 44 of `t`'s buffer, where `t(1,2,4)`
lives. Every view's `data()` returns the root tensor's buffer unshifted, and
`Base` says where the view starts in it.

The layouts answer the reverse question too. Given offset 44,
`Flat::Layout::physical_flat_to_logical_coords` returns (2,4). Offset 29 is
padding and offset 0 belongs to plane 0, so neither holds an element of `q`, and
the conversion reports an error for both. When you walk the raw buffer, ask
`is_physical_flat_in_layout` first. It answers the same question without
reporting, which matters on a target whose error handler halts.

## What a view holds

A view stores its source through `ExprStorage` (`fused/expr_storage.h`):

| Source | Stored as | Why |
|--------|-----------|-----|
| A tensor | `const Tensor &` | A copy would duplicate the buffer |
| A view or an expression node | a `const` copy | It is a reference plus compile-time shape |

What a view keeps depends on its source, with the same rule for every view.
Reverse the example, a row slice of a squeeze of a tensor, and the arrows swap:
the squeeze keeps a reference to the tensor, and the slice keeps a copy of the
squeeze.

In the example, `q` holds its own copy of the `Plane` object, and that copy holds
a reference to `t`. No elements get copied. On x86-64, `t` is 384 bytes, `p` is 8
(the reference) and `q` is 16. The extra 8 bytes in `q` are padding: both views
derive from `detail::BaseExprTag`, and C++ won't let two empty base subobjects of
the same type share an address.

The copy is what lets you build a view on a temporary view:

```cpp
auto q = Flat(Plane(t));   // Plane(t) dies at the semicolon
FusedMatrix<double, 3, 5> m;
m = q;                     // fine: q has its own Plane
```

If `q` held a reference instead, `m = q` would read a dead object, and
AddressSanitizer would report stack use after scope.

## Adding a view

A view is a layout plus a class around it. Look through the adapters in
`layout_adapters.h` before you write a layout: plenty of views turn out to be a
slice or a permutation.

The example in this section and the next keeps every `Step`-th element along one
axis, like `a[:, ::2]` in NumPy. It is not part of the library.

**1. The class.** Derive from `StridedViewBase`, name the layout, inherit the
constructor and set `ViewName` for `printLayoutInfo`.

```cpp
template <typename Source, my_size_t Axis, my_size_t Step>
class SteppedView
    : public StridedViewBase<SteppedView<Source, Axis, Step>, Source,
                             SteppedLayout<typename Source::Layout, Axis, Step>>
{
    using Base = StridedViewBase<SteppedView<Source, Axis, Step>, Source,
                                 SteppedLayout<typename Source::Layout, Axis, Step>>;

public:
    static constexpr const char *ViewName = "SteppedView";

    using Base::Base;
};
```

The base class gives you element access, SIMD evaluation, `getDim`, `getStride`,
`data()`, the alias check, and copy and move without assignment. Evaluation
loads whole SIMD vectors when the layout is contiguous and gathers element by
element when it isn't. Add what your view needs on top of that: `DiagonalView`
and `SubVectorView` add one-index access, and `PermutedViewConstExpr` adds
`transpose()`.

**2. The traits.** Write an `expression::traits` and an
`algebra::algebraic_traits` specialization, each in its own header, and include
them from the umbrella headers `expression_traits/expression_traits.h` and
`algebra/algebraic_traits.h`. Start from `squeeze_view_traits.h` and
`squeeze_view_algebraic_traits.h` and change the names. `OwnsMemory` must be
`false`, since that tells `ExprStorage` to copy the view. If you skip the
expression traits, the build stops with "incomplete type expression::traits<...>"
the first time the view appears in an expression or under another view.

**3. A factory method,** if the call site reads better with one. `row<I>()`,
`column<J>()`, `block<I, J, Nr, Nc>()`, `diagonal()`, `head<K>()`, `tail<K>()`,
`segment<Start, Len>()` and `transpose_view()` all return views.

**4. Tests,** in `tests/catch2_tests/fused/views/test_<view>.cpp`:

- the shape, and every element against the source
- contiguity
- a view of a temporary view
- assignment into a tensor, and use in an expression
- the compile-time errors, as commented-out lines you uncomment one at a time

Then add the view to `test_view_composition.cpp`, on top of another view and
underneath one, and to `test_expression_lifetime.cpp`.

Every view follows two rules. It is read-only: `data()` returns a const pointer,
and there is no non-const overload. And `einsum` and `matmul` reject views,
except a transpose of a tensor, so copy a view into a `FusedMatrix` before you
multiply it.

## Adding a layout

A strided layout places each element with three values, `LogicalDims`, `Strides`
and `Base`:

```
offset(c) = Base + c[0]·Strides[0] + c[1]·Strides[1] + ...
```

`StridedLayoutBase` and `LayoutBase` derive the rest from those three and
`NumDims`: sizes, bounds checks, contiguity, and the conversions both ways,
logical to physical and physical back to logical. A mapping you can't write in
this form can't be a strided layout. Reshaping padded storage is the usual
example. A [2,6] double tensor padded to [2,8] keeps logical element 7 at offset
9. Reshaped to [3,4], the same element would need offset 7, and no strides give
both. Strides are unsigned too, so a layout can't walk an axis backwards.

Every layout in the library is strided. `LayoutBase` is a class of its own
because the shape half needs no strides: a layout that isn't strided would derive
from it and write its own conversions. None exists yet, and views need a strided
one, since `StridedViewBase` reads `stride(i)` and `is_contiguous()`.

An adapter:

- derives from `StridedLayoutBase<YourLayout, N>`, where `N` is its rank
- defines `NumDims`, `LogicalDims`, `Strides` and `Base` as public static
  constexpr members
- reads nothing from its source except `Src::NumDims`, `Src::logical_dim(i)`,
  `Src::stride(i)` and `Src::Base`

Every layout provides those four, the tensor's included, so an adapter written
this way works on top of any other.

The four values have to be public. The bases read them as `Derived::Strides` and
so on, and a base class gets no special access to the class that derives from
it, so `protected` won't do. Whatever you write to compute them goes under
`private:`, like `SqueezedLayout::keep` and `PermutedLayout::reorder`. Declare
such a helper above the constant that calls it: a static member's initializer
only sees what is declared before it. The bases hide their own helpers the same
way. `LogicalStrides` is protected, since `StridedLayoutBase` reads it, and code
outside the layouts calls `logical_stride(i)`, which checks the index.

```cpp
template <typename Src, my_size_t Axis, my_size_t Step>
struct SteppedLayout : StridedLayoutBase<SteppedLayout<Src, Axis, Step>, Src::NumDims>
{
    static constexpr my_size_t NumDims = Src::NumDims;

    static_assert(Step > 0, "SteppedLayout: step must be at least 1");
    static_assert(Axis < NumDims, "SteppedLayout: axis must be less than the source's number of dimensions");

private:
    static constexpr Array<my_size_t, NumDims> make(bool strides) noexcept
    {
        Array<my_size_t, NumDims> result{};
        for (my_size_t i = 0; i < NumDims; ++i)
        {
            if (strides)
                result[i] = i == Axis ? Src::stride(i) * Step : Src::stride(i);
            else
                result[i] = i == Axis ? (Src::logical_dim(i) + Step - 1) / Step : Src::logical_dim(i);
        }
        return result;
    }

public:
    static constexpr Array<my_size_t, NumDims> LogicalDims = make(false);
    static constexpr Array<my_size_t, NumDims> Strides = make(true);
    static constexpr my_size_t Base = Src::Base;
};
```

With this layout, the class above and its traits, `SteppedView<FusedMatrix<double, 4, 6>, 1, 2>`
is a [4,3] view of columns 0, 2 and 4. It works in expressions and under a
`MultiSliceView` the same as the built-in views. It converts both ways with no
extra code: offset 2 is element (0,1) of the view, and offset 1, column 1 of the
matrix, is no element of it.

Check template arguments with `static_assert`, one clear message per mistake.
When a check indexes the source with a template argument, wrap the index in
`detail::safe_axis` so a bad axis reports once instead of twice.
`detail::no_duplicates` and `detail::max_or_zero` cover parameter packs.

Contiguity decides speed. Views over a contiguous layout load whole SIMD
vectors, and the rest gather one element at a time.

Tests go in `tests/catch2_tests/fused/layouts/unitest_layout_adapters.cpp`: dims,
strides and `Base` over a tensor and over another adapter, every element both
ways through `check_two_way` from `layout_two_way.h`, and the compile-time
errors as commented-out lines.

## Where a layout function goes

Each function goes in the most general class that has everything it needs.

| It needs | Class | What lives there |
|----------|-------|------------------|
| The dims | `LayoutBase` | `LogicalSize`, `num_dims`, `logical_dim`, `logical_stride`, `is_logical_index_in_bounds`, `logical_flat_to_logical_coords`, `logical_coords_to_logical_flat` |
| Dims, strides and `Base` | `StridedLayoutBase` | `stride`, `is_contiguous`, `logical_flat_to_physical_flat`, `logical_coords_to_physical_flat`, `is_physical_flat_in_layout`, `physical_flat_to_logical_coords`, `physical_flat_to_logical_flat` |
| The padding policy, or the padded grid it describes | `StridedLayout` | `PhysicalSize`, `PadPolicyType`, `physical_flat_to_physical_coords`, `physical_coords_to_physical_flat` |
| What one view does to its source | That view's adapter | Its `LogicalDims`, `Strides` and `Base` |

To place a new function, go down the table and stop at the first row that has
everything the function reads:

1. Only the dims: `LayoutBase`.
2. Strides or `Base` as well: `StridedLayoutBase`.
3. The padding policy or the padded grid: `StridedLayout`.
4. Something only one view knows: that view's adapter.

Then check the choice. Move the function one level more general. If it still
compiles and means the same for every class there, move it.

Two functions show both outcomes:

- `physical_flat_to_logical_coords` reads `Strides`, `Base` and `LogicalDims`.
  Every strided layout has those, and "which element of this layout sits at this
  offset?" means the same for a slice or a transpose as for a tensor. So it lives
  in `StridedLayoutBase`, and every view gets it.
- `physical_flat_to_physical_coords` stays in `StridedLayout`, even though its
  loop reads only `Strides`. Its range check reads `PhysicalSize`, which only the
  root has, so one level up it doesn't compile. It wouldn't mean the same
  either. Physical coordinates are a place in the padded grid, and only a
  tensor's layout is that grid. On a slice, the same division would return the
  tensor's coordinates, not the slice's. On a transpose, whose strides are out
  of order, it would return nonsense.

## Adding a padding policy

A padding policy fixes the physical shape of a tensor's buffer. There are two:

- `SimdPaddingPolicy` rounds the last axis up to a multiple of the SIMD width.
  Tensors use it.
- `NoPaddingPolicy` pads nothing. It works with `GENERICARCH` alone, where the
  SIMD width is 1.

Every place that reads a padding policy is on the tensor side:

- `DenseAccess` sizes the buffer with `PhysicalSize`
- `StridedLayout` computes strides from `PhysicalDims`, and checks its physical
  conversions against `PhysicalSize` and `PhysicalDims`
- the reduction and comparison kernels walk the buffer as
  `PhysicalSize / PaddedLastDim` rows of `LastDim` elements, and printing a
  tensor reads `PhysicalDims`. Both reach the policy through
  `Layout::PadPolicyType`
- the evaluation kernel walks its output the same way, but builds the output's
  policy itself, as `SimdPaddingPolicy` over the expression's dims
  (`OutputPadPolicy` in `kernel_ops/kernel_eval.h`)

Views never see a policy, and neither do the adapters: they read strides, and
the padding is already in those.

A policy is a `template <typename T, my_size_t... Dims> struct` with these static
constexpr members:

| Member | Value |
|--------|-------|
| `NumDims` | `sizeof...(Dims)` |
| `LogicalDims` | `Array` of `Dims...` |
| `PhysicalDims` | `LogicalDims` with the last entry padded |
| `LastDim` | `LogicalDims[NumDims - 1]` |
| `PaddedLastDim` | `PhysicalDims[NumDims - 1]` |
| `LogicalSize` | product of `LogicalDims` |
| `PhysicalSize` | product of `PhysicalDims` |
| `SimdWidth` | elements per SIMD register, 1 without SIMD padding |

Pad the last axis and nothing else, because the kernels assume whole rows. On a
SIMD build, keep `PaddedLastDim` a multiple of the SIMD width. Otherwise some rows
start on misaligned addresses, and the aligned loads fault there.

`FusedTensorND` picks its policy in one line:

```cpp
using AccessPolicy = DenseAccess<T, SimdPaddingPolicy, StaticStorage, Dims...>;
```

No template parameter exposes it, so changing that line changes every tensor.
`OutputPadPolicy` names `SimdPaddingPolicy` on its own, so change it too. Test
the policy on its own in `tests/catch2_tests/fused/padding_policies/`, like
`unitest_simd_padding_policy.cpp`, then run the full suite.
