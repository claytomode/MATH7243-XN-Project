"""Shared code for the intracranial hemorrhage CT classification project."""

CLASSES = [
    "normal",
    "epidural",
    "intraparenchymal",
    "intraventricular",
    "multi",
    "subarachnoid",
    "subdural",
]

WINDOWS = (
    "brain_bone_window",
    "brain_window",
    "max_contrast_window",
    "subdural_window",
)
