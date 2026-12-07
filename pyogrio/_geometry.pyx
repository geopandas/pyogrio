import warnings

from pyogrio._ogr cimport *
from pyogrio._err cimport *
from pyogrio._err import CPLE_BaseError, NullPointerError
from pyogrio.errors import DataLayerError, GeometryError


# Mapping of OGR integer geometry types to WKT type names.
GEOMETRY_TYPES = {
    wkbUnknown: "Unknown",
    wkbPoint: "Point",
    wkbLineString: "LineString",
    wkbPolygon: "Polygon",
    wkbMultiPoint: "MultiPoint",
    wkbMultiLineString: "MultiLineString",
    wkbMultiPolygon: "MultiPolygon",
    wkbGeometryCollection: "GeometryCollection",
    wkbNone: None,
    wkbLinearRing: "LinearRing",
    wkbPointM: "Point M",
    wkbLineStringM: "LineString M",
    wkbPolygonM: "Polygon M",
    wkbMultiPointM: "MultiPoint M",
    wkbMultiLineStringM: "MultiLineString M",
    wkbMultiPolygonM: "MultiPolygon M",
    wkbGeometryCollectionM: "GeometryCollection M",
    wkbPointZM: "Point ZM",
    wkbLineStringZM: "LineString ZM",
    wkbPolygonZM: "Polygon ZM",
    wkbMultiPointZM: "MultiPoint ZM",
    wkbMultiLineStringZM: "MultiLineString ZM",
    wkbMultiPolygonZM: "MultiPolygon ZM",
    wkbGeometryCollectionZM: "GeometryCollection ZM",
    wkbPoint25D: "Point Z",
    wkbLineString25D: "LineString Z",
    wkbPolygon25D: "Polygon Z",
    wkbMultiPoint25D: "MultiPoint Z",
    wkbMultiLineString25D: "MultiLineString Z",
    wkbMultiPolygon25D: "MultiPolygon Z",
    wkbGeometryCollection25D: "GeometryCollection Z",
}

GEOMETRY_TYPE_CODES = {v: k for k, v in GEOMETRY_TYPES.items()}

# 2.5D/Z also represented using negative numbers not enumerated above
GEOMETRY_TYPES.update({
    -2147483647: "Point Z",
    -2147483646: "LineString Z",
    -2147483645: "Polygon Z",
    -2147483644: "MultiPoint Z",
    -2147483643: "MultiLineString Z",
    -2147483642: "MultiPolygon Z",
    -2147483641: "GeometryCollection Z",
})

# Deprecated geometry type names for backwards compatibility
GEOMETRY_TYPE_CODES_OLD = {
    "2.5D Point": wkbPoint25D,
    "2.5D LineString": wkbLineString25D,
    "2.5D Polygon": wkbPolygon25D,
    "2.5D MultiPoint": wkbMultiPoint25D,
    "2.5D MultiLineString": wkbMultiLineString25D,
    "2.5D MultiPolygon": wkbMultiPolygon25D,
    "2.5D GeometryCollection": wkbGeometryCollection25D,
    "PointM": wkbPointM,
    "Measured LineString": wkbLineStringM,
    "Measured Polygon": wkbPolygonM,
    "Measured MultiPoint": wkbMultiPointM,
    "Measured MultiLineString": wkbMultiLineStringM,
    "Measured MultiPolygon": wkbMultiPolygonM,
    "Measured GeometryCollection": wkbGeometryCollectionM,
    "Measured 3D Point": wkbPointZM,
    "Measured 3D LineString": wkbLineStringZM,
    "Measured 3D Polygon": wkbPolygonZM,
    "Measured 3D MultiPoint": wkbMultiPointZM,
    "Measured 3D MultiLineString": wkbMultiLineStringZM,
    "Measured 3D MultiPolygon": wkbMultiPolygonZM,
    "Measured 3D GeometryCollection": wkbGeometryCollectionZM,
}


cdef str get_geometry_type(void *ogr_layer):
    """Get geometry type for layer.

    Parameters
    ----------
    ogr_layer : pointer to open OGR layer
        The open OGR layer to get the geometry type for.

    Returns
    -------
    str
        geometry type

    """
    cdef void *ogr_featuredef = NULL
    cdef OGRwkbGeometryType ogr_type

    try:
        with nogil:
            ogr_featuredef = OGR_L_GetLayerDefn(ogr_layer)
        ogr_featuredef = check_pointer(ogr_featuredef)
    except NullPointerError:
        raise DataLayerError("Could not get layer definition")

    except CPLE_BaseError as exc:
        raise DataLayerError(str(exc))

    ogr_type = OGR_FD_GetGeomType(ogr_featuredef)

    if ogr_type not in GEOMETRY_TYPES:
        raise GeometryError(f"Geometry type is not supported: {ogr_type}")

    return GEOMETRY_TYPES[ogr_type]


cdef OGRwkbGeometryType get_geometry_type_code(str geometry_type) except *:
    """Get geometry type code for string geometry type.

    Parameters
    ----------
    geometry_type : str
        Geometry type as a string.

    Returns
    -------
    int
        geometry type code

    """
    geometry_type_code = GEOMETRY_TYPE_CODES.get(geometry_type, None)
    if geometry_type_code is not None:
        return geometry_type_code

    # Backwards compatibility for some old geometry type names
    geometry_type_code = GEOMETRY_TYPE_CODES_OLD.get(geometry_type, None)
    if geometry_type_code is not None:
        warnings.warn(
            f"geometry type name '{geometry_type}' is deprecated, please use "
            f"'{GEOMETRY_TYPES[geometry_type_code]}' instead.",
            category=FutureWarning,
            stacklevel=2
        )
        return geometry_type_code

    # No geometry type code found, so raise an error
    raise GeometryError(f"Geometry type is not supported: {geometry_type}")
