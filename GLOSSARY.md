# Street Change Detection

Finding lasting changes to street structure by comparing two street-view photographs of the same place taken at different times, using classical computer vision only.

## Language

### Inputs

**Image Pair**:
Two photographs of the same street location taken at different times: the Before and the After.
_Avoid_: image couple, frames

**Before**:
The earlier photograph of an Image Pair; the frame of reference that the After is aligned onto.
_Avoid_: reference, t0, image A

**After**:
The later photograph of an Image Pair.
_Avoid_: query, t1, image B

**View**:
A flat, normal-camera Image Pair cut from a pair of panoramas at a fixed heading.
_Avoid_: crop, tile, patch

### What we look for

**Change**:
A lasting alteration to street structure between the two times of an Image Pair, such as a sign, barrier or construction appearing, disappearing or being modified.
_Avoid_: difference, change pixel, anomaly

**Nuisance**:
An apparent difference in an Image Pair that is not a Change: lighting, shadow, weather, season, misalignment between the photographs, and Transient Objects.
_Avoid_: noise (when meaning this specific concept), false change

**Transient Object**:
A vehicle or person in either photograph; never a Change, even when it is present in only one of them.
_Avoid_: dynamic object, moving object

**Change Region**:
One connected area of an Image Pair judged to be a Change, carrying its Direction and a score.
_Avoid_: blob, detection, contour

**Suppressed Region**:
A Change Region discarded because it lies mostly inside a Transient Object in either photograph.
_Avoid_: filtered region, removed blob

**Direction**:
Whether a Change Region shows structure that Appeared (only in the After), Disappeared (only in the Before) or was Modified (present in both but different).
_Avoid_: change type, polarity

### Pipelines

**Pipeline Variant**:
One complete way of turning an Image Pair into a change result; the variants are compared against each other.
_Avoid_: model, method

**Baseline**:
The Pipeline Variant that compares the photographs directly, without Registration.

**Plain**:
The Pipeline Variant that performs Registration and then a simple brightness difference.

**Robust**:
The Pipeline Variant that performs Registration and then a Nuisance-resistant comparison.

**Registration**:
Aligning the After onto the Before so the same scene points overlap.
_Avoid_: matching, stitching

**Low Confidence**:
The state of an Image Pair whose Registration is too weak for its Change Regions to be trusted.
_Avoid_: failed, invalid

### App modes

**Inspect**:
The app mode in which a person examines one Image Pair and receives its Changes.

**Evaluate**:
The app mode that shows how each Pipeline Variant scores against annotated datasets.
_Avoid_: benchmark mode
