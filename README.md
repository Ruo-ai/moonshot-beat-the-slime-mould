# Beat the slime mould — entry

`entry.py` designs a railway from population cells and peaks only.

Method: candidate-graph selection. Nodes are the 50 peaks, population-weighted
2 km bin centroids, and a 2 km triangular Steiner grid over populated areas.
Edges are Delaunay + 6-nearest-neighbour (<=4.5 km) + direct peak-peak links
(<=18 km). A metric-MST backbone over peaks is grown by greedy coverage
(newly covered population per connection km), then repaired by adding edges
that most reduce peak-pair detour and close cycles around vulnerable bridges,
then pruned in prune/repair cycles under a connectivity guard. Three fixed
target sets (coverage/detour/cut-off) are run and the shortest network meeting
proxy floors (coverage >= 0.755, detour <= 1.43, cut-off <= 0.09 over all
50 peaks) is kept. Deterministic; numpy/scipy only; ~30-110 s per practice city.

Practice score: 75.5 average (Berlin 50.8, Madrid 64.5, Seoul 62.0,
Vienna 75.0, Warsaw 125.3), beating the real railway on all three tests in
all five cities. Slime mould baseline: 129.5.
