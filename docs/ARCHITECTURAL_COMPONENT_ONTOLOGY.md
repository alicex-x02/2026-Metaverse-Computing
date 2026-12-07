# Architectural component ontology

The category registry covers building, wall, roof, window, door, chimney, tower, spire, dome, column, beam, frame, foundation, stairs, balcony, railing and decorative element. Each category appears exactly once with present, absent, uncertain, or not observable status. Present categories require a reference-backed instance. Provisional instances of uncertain openings can be investigated with a bounded search. Interior is analyzed as space after grounding.

Python assigns category IDs in ontology order and instance IDs in stable label order, so reordering the model's output does not reorder registered instances. Each task records its own appearance, shape, source evidence, registered views and priority. The 3D registry keeps separate occupancy and air hypotheses, and retains reasons for deferrals.
