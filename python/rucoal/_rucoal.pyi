# Type stubs of the native module, one section per binding file in crates/rucoal-py/src.

from collections.abc import Sequence
from typing import ClassVar, Self, final

type Vec3 = Sequence[float]
type Mat3 = Sequence[Sequence[float]]

# ---------------------------------------------------------------- lib.rs

def sphere_sphere_distance(
    c1: tuple[float, float, float] | list[float],
    r1: float,
    c2: tuple[float, float, float] | list[float],
    r2: float,
) -> float: ...

# ---------------------------------------------------------------- math.rs

class Transform3s:
    def __init__(self, *args: Transform3s | Mat3 | Vec3) -> None: ...
    @staticmethod
    def Identity() -> Transform3s: ...
    def getTranslation(self) -> list[float]: ...
    def getRotation(self) -> list[list[float]]: ...
    def setTranslation(self, t: Vec3) -> None: ...
    def setRotation(self, r: Mat3) -> None: ...
    def setTransform(self, r: Mat3, t: Vec3) -> None: ...
    def setIdentity(self) -> None: ...
    def isIdentity(self, prec: float = 1e-12) -> bool: ...
    def transform(self, v: Vec3) -> list[float]: ...
    def inverseInPlace(self) -> Self: ...
    def inverse(self) -> Transform3s: ...
    def inverseTimes(self, other: Transform3s) -> Transform3s: ...
    def __mul__(self, other: Transform3s) -> Transform3s: ...
    def __imul__(self, other: Transform3s) -> Self: ...

# ---------------------------------------------------------------- shape.rs

@final
class OBJECT_TYPE:
    OT_UNKNOWN: ClassVar[OBJECT_TYPE]
    OT_BVH: ClassVar[OBJECT_TYPE]
    OT_GEOM: ClassVar[OBJECT_TYPE]
    OT_OCTREE: ClassVar[OBJECT_TYPE]
    OT_HFIELD: ClassVar[OBJECT_TYPE]
    def __int__(self) -> int: ...

@final
class NODE_TYPE:
    BV_UNKNOWN: ClassVar[NODE_TYPE]
    BV_AABB: ClassVar[NODE_TYPE]
    BV_OBB: ClassVar[NODE_TYPE]
    BV_RSS: ClassVar[NODE_TYPE]
    BV_kIOS: ClassVar[NODE_TYPE]
    BV_OBBRSS: ClassVar[NODE_TYPE]
    BV_KDOP16: ClassVar[NODE_TYPE]
    BV_KDOP18: ClassVar[NODE_TYPE]
    BV_KDOP24: ClassVar[NODE_TYPE]
    GEOM_BOX: ClassVar[NODE_TYPE]
    GEOM_SPHERE: ClassVar[NODE_TYPE]
    GEOM_CAPSULE: ClassVar[NODE_TYPE]
    GEOM_CONE: ClassVar[NODE_TYPE]
    GEOM_CYLINDER: ClassVar[NODE_TYPE]
    GEOM_CONVEX: ClassVar[NODE_TYPE]
    GEOM_PLANE: ClassVar[NODE_TYPE]
    GEOM_HALFSPACE: ClassVar[NODE_TYPE]
    GEOM_TRIANGLE: ClassVar[NODE_TYPE]
    GEOM_OCTREE: ClassVar[NODE_TYPE]
    GEOM_ELLIPSOID: ClassVar[NODE_TYPE]
    HF_AABB: ClassVar[NODE_TYPE]
    HF_OBBRSS: ClassVar[NODE_TYPE]
    def __int__(self) -> int: ...

# Methods of coal's ShapeBase that every shape class has; not a runtime class.
class _ShapeBase:
    def getSweptSphereRadius(self) -> float: ...
    def setSweptSphereRadius(self, radius: float) -> None: ...
    def getNodeType(self) -> NODE_TYPE: ...
    def getObjectType(self) -> OBJECT_TYPE: ...
    def clone(self) -> Self: ...

class TriangleP(_ShapeBase):
    a: list[float]
    b: list[float]
    c: list[float]
    def __init__(self, *args: TriangleP | Vec3) -> None: ...

class Box(_ShapeBase):
    halfSide: list[float]
    def __init__(self, *args: Box | Vec3 | float) -> None: ...

class Sphere(_ShapeBase):
    radius: float
    def __init__(self, *args: Sphere | float) -> None: ...

class Ellipsoid(_ShapeBase):
    radii: list[float]
    def __init__(self, *args: Ellipsoid | Vec3 | float) -> None: ...

class Capsule(_ShapeBase):
    radius: float
    halfLength: float
    def __init__(self, *args: Capsule | float) -> None: ...

class Cone(_ShapeBase):
    radius: float
    halfLength: float
    def __init__(self, *args: Cone | float) -> None: ...

class Cylinder(_ShapeBase):
    radius: float
    halfLength: float
    def __init__(self, *args: Cylinder | float) -> None: ...

class Halfspace(_ShapeBase):
    n: list[float]
    d: float
    def __init__(self, *args: Halfspace | Vec3 | float) -> None: ...

class Plane(_ShapeBase):
    n: list[float]
    d: float
    def __init__(self, *args: Plane | Vec3 | float) -> None: ...

# ---------------------------------------------------------------- collision.rs

@final
class GJKInitialGuess:
    DefaultGuess: ClassVar[GJKInitialGuess]
    CachedGuess: ClassVar[GJKInitialGuess]
    BoundingVolumeGuess: ClassVar[GJKInitialGuess]
    def __int__(self) -> int: ...

@final
class GJKVariant:
    DefaultGJK: ClassVar[GJKVariant]
    PolyakAcceleration: ClassVar[GJKVariant]
    NesterovAcceleration: ClassVar[GJKVariant]
    def __int__(self) -> int: ...

@final
class GJKConvergenceCriterion:
    Default: ClassVar[GJKConvergenceCriterion]
    DualityGap: ClassVar[GJKConvergenceCriterion]
    Hybrid: ClassVar[GJKConvergenceCriterion]
    def __int__(self) -> int: ...

@final
class GJKConvergenceCriterionType:
    Relative: ClassVar[GJKConvergenceCriterionType]
    Absolute: ClassVar[GJKConvergenceCriterionType]
    def __int__(self) -> int: ...

@final
class CollisionRequestFlag:
    CONTACT: ClassVar[CollisionRequestFlag]
    DISTANCE_LOWER_BOUND: ClassVar[CollisionRequestFlag]
    NO_REQUEST: ClassVar[CollisionRequestFlag]
    def __int__(self) -> int: ...

@final
class CPUTimes:
    @property
    def wall(self) -> float: ...
    @property
    def user(self) -> float: ...
    @property
    def system(self) -> float: ...

class Contact:
    b1: int
    b2: int
    normal: list[float]
    nearest_points: list[list[float]]
    pos: list[float]
    penetration_depth: float
    def __init__(self) -> None: ...
    def getNearestPoint1(self) -> list[float]: ...
    def getNearestPoint2(self) -> list[float]: ...

# Attributes of coal's QueryRequest base; not a runtime class.
class _QueryRequest:
    gjk_tolerance: float
    gjk_max_iterations: int
    gjk_variant: GJKVariant
    gjk_convergence_criterion: GJKConvergenceCriterion
    gjk_convergence_criterion_type: GJKConvergenceCriterionType
    gjk_initial_guess: GJKInitialGuess
    enable_cached_gjk_guess: bool
    cached_gjk_guess: list[float]
    cached_support_func_guess: list[int]
    epa_max_iterations: int
    epa_tolerance: float
    enable_timings: bool

# Attributes of coal's QueryResult base; not a runtime class.
class _QueryResult:
    cached_gjk_guess: list[float]
    cached_support_func_guess: list[int]
    @property
    def timings(self) -> CPUTimes: ...

class CollisionRequest(_QueryRequest):
    num_max_contacts: int
    enable_contact: bool
    enable_distance_lower_bound: bool
    security_margin: float
    break_distance: float
    distance_upper_bound: float
    def __init__(self, *args: CollisionRequestFlag | int) -> None: ...

class CollisionResult(_QueryResult):
    distance_lower_bound: float
    def __init__(self) -> None: ...
    def isCollision(self) -> bool: ...
    def numContacts(self) -> int: ...
    def addContact(self, c: Contact) -> None: ...
    def getContact(self, i: int) -> Contact: ...
    def getContacts(self) -> list[Contact]: ...
    def clear(self) -> None: ...

class DistanceRequest(_QueryRequest):
    enable_nearest_points: bool
    enable_signed_distance: bool
    rel_err: float
    abs_err: float
    # Mirrors coal: rel_err sets enable_signed_distance, abs_err sets rel_err.
    def __init__(
        self,
        enable_nearest_points: bool = True,
        rel_err: float | None = None,
        abs_err: float | None = None,
    ) -> None: ...

class DistanceResult(_QueryResult):
    min_distance: float
    normal: list[float]
    b1: int
    b2: int
    def __init__(self) -> None: ...
    @property
    def nearest_points(self) -> list[list[float]]: ...
    def getNearestPoint1(self) -> list[float]: ...
    def getNearestPoint2(self) -> list[float]: ...
    def clear(self) -> None: ...
