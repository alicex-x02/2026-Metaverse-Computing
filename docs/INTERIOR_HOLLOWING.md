# Interior hollowing and offline navigation

The interior tool clears existing excess blocks. Its input is a proposed mask derived from the current initial geometry, rather than a generated layout. It never adds furniture, partitions or stories.

1. Fill enclosed voids in the analysis volume to estimate the envelope. Use occupied height columns to choose a foundation level and distance to the envelope boundary to derive an adaptive protected shell. Require vertically adjacent core cells to exclude one-cell cracks.
2. Mark original exposed surfaces, floor/foundation, and identifiable special blocks protected. Only occupied cells in the core outside those protections are candidates. Thin leaking shells can return `uncertain_enclosure` and leave the building untouched. An existing empty core reports `already_clear`.
3. The structural policy budgets occupied exterior changes separately from interior removal. material changes, added blocks and interior removals have independent limits. Axis projection IoU and source exterior occupancy are checked as preservation proxies. A floor tool only accepts a grounded, supported, clear floor patch at the established level.
4. Compare initial and final sections and render overlays for protected surfaces, the removal mask and tested paths. Statistics retain measured and unmeasured fields separately.

The navigation proxy centers a player column in each cell with 1.8 blocks of headroom, models slab height, treats pane centers and corner stairs conservatively and permits upward straight-stair traversal along its resolved direction. It requires floor support, searches horizontal moves with permitted step heights and distinguishes closed doors from manually opened wooden doors. An open door is crossed along the frame axis. If a valid entrance can be connected to a unique interior side, it measures BFS reachability and records a path, visited-cell count, estimated walkable floor coverage and a bounded obstacle list. Search-limit and uncertain inside/outside results remain unmeasured.

Player physics, redstone, dynamic updates and Minecraft world validation are outside the offline proxy. Seem Kirke's voxel shell did not yield a defensible enclosed core or confirmed doorway, so no excavation or entrance was created.
