# Astra and Luna V5 failure comparison

## Publisher perception and material edits

Astra described a towered church and distinguished three individual long-facade window positions in the publisher image. It also identified a door at the towerward end of the nave. Luna described two nave windows and an upper tower opening as separate instances. Astra did not enumerate a tower opening, so there is no Astra tower-window localization attempt.

An independent review of the publisher image after the runs counted three arched windows along the visible nave, a separate arched opening under the shorter roof toward the apse, a door-shaped arch at the tower end of the nave, and distinct upper tower openings. The tower openings' function and the door's accessibility were not verified from the image. The review was unavailable to both agents during execution. The image's unregistered camera prevents a defensible pixel or voxel accuracy score and leaves unseen facades unassessed.

Both perceived the nave, roof, tower, spire and finial. Astra additionally described the chancel and apse roofing and wall divisions. Luna marked the stone base course present, while Astra marked the foundation not observable. Both marked frame not observable. Luna marked beam absent; Astra marked it not observable. Both marked chimney, dome, column, stairs, balcony and railing absent from their observations. Apse/chancel subdivisions and finial received no independently verified edit, and the frozen material scheduler targeted its four major surfaces first. Astra used three cameras for those surfaces (front, isometric, top), compared with Luna's four. All four Astra surface boxes passed deterministic checks in each branch. The critic ran once in each Astra branch after the committed material update.

## Opening failure by instance and stage

| Astra instance | Iteration 2, both branches | Iteration 3, MobileSAM | Latest Boxes stage |
| --- | --- | --- | --- |
| Chancelward nave window | Front, no proposed box | Right, no proposed box | Right crop saved, localization budget-blocked |
| Middle nave window | Front, no proposed box | Right, no proposed box | Right crop saved, localization budget-blocked |
| Window nearest doorway | Front, no proposed box | Right, no proposed box | Right crop saved, localization budget-blocked |
| Towerward nave door | Wider front crop, no proposed box | Back, no proposed box | Back crop saved, localization budget-blocked |

All three window instances saw identical registered crop bounds within each selected camera. The front windows used bounds `[343, 174, 712, 517]` and showed mostly roof and tower, with the lower facade clipped at the crop edge. The right windows used bounds `[369, 174, 474, 314]` and showed the tower in close-up. Neither supplied distinct views of the three nave windows described in perception. The frozen inventory provides an opening-type geometry hint shared among instances, without instance-specific spatial evidence. Astra moved to a different camera on the next round and requested a different camera for the doorway (back instead of Luna's right). No opening became actionable. There were no Astra opening predictions to validate geometrically, prompt SAM with or send to the functional tools.

Luna proposed no initial opening boxes. In round 3 it submitted a door box in each condition. Boxes passed the operational pixel checks but returned `missing_or_overlarge_opening_air` from the air/geometry check. MobileSAM rejected the door proposal at `low_model_confidence` before segmentation. Both models left the entire occupied layout intact. The tests observed earlier failures than functional block validation and interior clearance. The saved route status was unmeasured, with zero registered entrances.

## Model evidence and representation

The shared identical crops are a limitation of the registered voxel observation path for this scene. Astra's empty structured responses establish abstention at localization in these views. They cannot identify whether more distinctive views, Gaussian evidence or different image detail would recover the opening. The existing offline 128-resolution check also found zero verified openings. That check and Luna's air-geometry rejection motivate testing missing or filled-in opening geometry separately from model vision. No independent SAM masks qualified in either V5 condition, and Astra's accepted SAM masks covered the four corroborated surfaces.

A Gaussian-first grounding experiment is justified as a hypothesis test. It could independently annotate the visible windows and door, register source cameras, project evidence into Gaussian space, and then measure which small openings survive voxel export. This study leaves V6 unimplemented. Its single scene, single unregistered publisher observation, and unequal reached iterations support no general capability ranking.
