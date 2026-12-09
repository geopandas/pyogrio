cmake_minimum_required(VERSION 3.20...4.4)
project(${SKBUILD_PROJECT_NAME} LANGUAGES C)

find_package(
  Python
  COMPONENTS Interpreter Development.Module ${SKBUILD_SABI_COMPONENT}
  REQUIRED)
find_package(Cython MODULE REQUIRED VERSION 3.1)
include(UseCython)

## Find GDAL

# find_package(GDAL CONFIG REQUIRED)
find_package(GDAL CONFIG QUIET)

# Eventually we want to rely just on standard CMake mechanisms to find GDAL, but
# for now for backwards compatibility, we still support the old environment variables
# as well as was done in setup.py.
#
# TEMPORARY: the whole block below (until verifying the minimum GDAL version) can
# be removed in a future release.
if(NOT GDAL_FOUND
   AND DEFINED ENV{GDAL_INCLUDE_PATH}
   AND DEFINED ENV{GDAL_LIBRARY_PATH}
   AND DEFINED ENV{GDAL_VERSION})
  message(
    WARNING
      "GDAL could not be found through its CMake config file, falling back to "
      "the GDAL_INCLUDE_PATH, GDAL_LIBRARY_PATH and GDAL_VERSION environment "
      "variables. Using those to locate GDAL is deprecated and support will be "
      "removed in a future release. Use the standard CMake mechanisms instead "
      "(e.g. set CMAKE_PREFIX_PATH to the installation location of GDAL, or "
      "set GDAL_DIR to the location of GDALConfig.cmake).")

  set(_gdal_include_dir "$ENV{GDAL_INCLUDE_PATH}")
  set(_gdal_library_dir "$ENV{GDAL_LIBRARY_PATH}")

  if(NOT EXISTS "${_gdal_include_dir}/gdal.h")
    message(FATAL_ERROR
      "gdal.h not found in GDAL_INCLUDE_PATH (${_gdal_include_dir})")
  endif()

  find_library(
    _gdal_library
    NAMES gdal
    PATHS "${_gdal_library_dir}"
    NO_DEFAULT_PATH)
  if(NOT _gdal_library)
    message(FATAL_ERROR
      "GDAL library not found in GDAL_LIBRARY_PATH (${_gdal_library_dir})")
  endif()

  set(GDAL_VERSION "$ENV{GDAL_VERSION}")
  string(REGEX MATCH "^([0-9]+)\\.([0-9]+)\\.([0-9]+)" _gdal_version_match
               "${GDAL_VERSION}")
  if(NOT _gdal_version_match)
    message(FATAL_ERROR
      "Invalid GDAL_VERSION environment variable: '${GDAL_VERSION}'")
  endif()
  set(GDAL_VERSION_MAJOR ${CMAKE_MATCH_1})
  set(GDAL_VERSION_MINOR ${CMAKE_MATCH_2})
  set(GDAL_VERSION_PATCH ${CMAKE_MATCH_3})

  # Create the same imported target as GDALConfig.cmake provides
  add_library(GDAL::GDAL UNKNOWN IMPORTED)
  set_target_properties(
    GDAL::GDAL
    PROPERTIES IMPORTED_LOCATION "${_gdal_library}"
               INTERFACE_INCLUDE_DIRECTORIES "${_gdal_include_dir}")
  message(STATUS "Using GDAL library from GDAL_LIBRARY_PATH: ${_gdal_library}")
elseif(NOT GDAL_FOUND)
  if(DEFINED ENV{GDAL_INCLUDE_PATH}
     OR DEFINED ENV{GDAL_LIBRARY_PATH}
     OR DEFINED ENV{GDAL_VERSION})
    message(
      WARNING
        "If specifying the GDAL_INCLUDE_PATH, GDAL_LIBRARY_PATH, or "
        "GDAL_VERSION environment variables, you need to specify all of them.")
  endif()
  # Call again with REQUIRED to get CMake's standard error message
  find_package(GDAL CONFIG REQUIRED)
endif()

set(PYOGRIO_MIN_GDAL_VERSION 3.6.0)
if(GDAL_VERSION VERSION_LESS PYOGRIO_MIN_GDAL_VERSION)
  message(FATAL_ERROR
    "GDAL >= ${PYOGRIO_MIN_GDAL_VERSION} is required, found ${GDAL_VERSION}")
endif()

message(STATUS "Found GDAL: ${GDAL_VERSION}")

## Setup and build Cython modules

if(SKBUILD_SABI_VERSION)
  if(CMAKE_VERSION VERSION_LESS 3.26)
    message(FATAL_ERROR
      "Building against the Limited API requires CMake >= 3.26 (found ${CMAKE_VERSION})")
  endif()
  message(STATUS "Building against the Limited API ${SKBUILD_SABI_VERSION}")
  set(_sabi_args USE_SABI ${SKBUILD_SABI_VERSION})
else()
  set(_sabi_args "")
endif()

set(CYTHON_EXTENSIONS
    _err
    _geometry
    _io
    _ogr
    _vsi)

foreach(module ${CYTHON_EXTENSIONS})
  cython_transpile(
    ${SKBUILD_PROJECT_NAME}/${module}.pyx
    LANGUAGE C
    INCLUDE_DIRECTORIES "./${SKBUILD_PROJECT_NAME}"
    OUTPUT_VARIABLE ${module}_c
    CYTHON_ARGS -X language_level=3
                -X freethreading_compatible=True
                -E "CTE_GDAL_MAJOR=${GDAL_VERSION_MAJOR},CTE_GDAL_MINOR=${GDAL_VERSION_MINOR},CTE_GDAL_PATCH=${GDAL_VERSION_PATCH}"
  )

  # Build python extension module from the cython generated .c file
  python_add_library(${module} MODULE "${${module}_c}" WITH_SOABI ${_sabi_args})
  # https://gdal.org/en/stable/development/cmake.html
  target_link_libraries(${module} PRIVATE GDAL::GDAL)
  # Explicitly include the source directory for compilation (to find arrow_abi.h header file)
  target_include_directories(${module} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/${SKBUILD_PROJECT_NAME}")
endforeach()

install(TARGETS ${CYTHON_EXTENSIONS} DESTINATION ${SKBUILD_PROJECT_NAME})

## Add GDAL/PROJ data files when building wheels

if("$ENV{PYOGRIO_PACKAGE_DATA}")
  if(NOT DEFINED ENV{GDAL_DATA})
    message(
      FATAL_ERROR
      "Could not find GDAL data files for packaging: the GDAL_DATA environment "
      "variable is not defined.")
  endif()
  cmake_path(CONVERT "$ENV{GDAL_DATA}" TO_CMAKE_PATH_LIST _gdal_data_dir)
  if(NOT EXISTS "${_gdal_data_dir}")
    message(
      FATAL_ERROR
      "Could not find GDAL data files for packaging: GDAL_DATA directory "
      "(${_gdal_data_dir}) does not exist.")
  endif()

  message(STATUS "Packaging gdal data from ${_gdal_data_dir}")
  install(DIRECTORY "${_gdal_data_dir}/" DESTINATION "${SKBUILD_PROJECT_NAME}/gdal_data")

  if(DEFINED ENV{PROJ_LIB} AND NOT DEFINED ENV{PROJ_DATA})
    # PROJ_LIB was deprecated in PROJ 9.1 and is planned to be removed by 10.0
    message(WARNING "Use PROJ_DATA instead of deprecated PROJ_LIB environment variable.")
  endif()

  if(DEFINED ENV{PROJ_DATA})
    set(_proj_data_var "$ENV{PROJ_DATA}")
  elseif(DEFINED ENV{PROJ_LIB})
    set(_proj_data_var "$ENV{PROJ_LIB}")
  else()
    message(
      FATAL_ERROR
      "Could not find PROJ data files for packaging: the PROJ_DATA environment "
      "variable is not defined.")
  endif()
  cmake_path(CONVERT "${_proj_data_var}" TO_CMAKE_PATH_LIST _proj_data_dir)
  if(NOT EXISTS "${_proj_data_dir}")
    message(
      FATAL_ERROR
      "Could not find PROJ data files for packaging: PROJ_DATA/PROJ_LIB directory "
      "(${_proj_data_dir}) does not exist.")
  endif()

  message(STATUS "Packaging proj data from ${_proj_data_dir}")
  install(DIRECTORY "${_proj_data_dir}/" DESTINATION "${SKBUILD_PROJECT_NAME}/proj_data")
endif()
