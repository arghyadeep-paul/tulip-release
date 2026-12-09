#ifndef TULIP_GRID_LAYOUT_H
#define TULIP_GRID_LAYOUT_H
#pragma once
/**
 * @file GridLayout.H
 * @brief tulip --grid-layout N <deck>: the AMR hierarchy of the deck at t = 0 and its load balance on N ranks, without
 *        allocating the state (GridLayout.cpp).
 */
namespace Tulip {
/// Builds the grids of the deck from the initial state and the refinement criterion of the problem, and prints their
/// distribution over nranks ranks. Call after the solver has been constructed (problem parameters, chemistry file, set-up).
void gridLayoutReport(int nranks);
} // namespace Tulip
#endif // TULIP_GRID_LAYOUT_H
