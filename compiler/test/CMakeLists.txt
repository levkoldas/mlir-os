configure_lit_site_cfg(
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.py.in
  ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
  MAIN_CONFIG ${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py)

add_lit_testsuite(check-ring0 "Running the ring0 compiler tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS FileCheck count not r0-opt r0-gen r0-lower)
