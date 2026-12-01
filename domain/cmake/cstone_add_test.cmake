function(cstone_add_test name)
  set(options "")
  set(one_value_args EXECUTABLE RANKS)
  cmake_parse_arguments(
    ARG "${options}" "${one_value_args}" "" ${ARGN}
  )

  if(NOT ARG_RANKS)
    set(ARG_RANKS 1)
  endif()

  if(NOT ARG_EXECUTABLE)
    message(FATAL_ERROR "cstone_add_test: EXECUTABLE required")
  endif()

  if(NOT TARGET ${ARG_EXECUTABLE})
    message(FATAL_ERROR "cstone_add_test: EXECUTABLE '${ARG_EXECUTABLE}' is not a target")
  endif()

  # $<TARGET_FILE:...> because add_test only auto-substitutes targets in the first COMMAND position, which mpiexec (below) displaces
  set(cmd "$<TARGET_FILE:${ARG_EXECUTABLE}>")

  separate_arguments(_preflags UNIX_COMMAND "${MPIEXEC_PREFLAGS}")
  if(ARG_RANKS GREATER 1)
    list(PREPEND cmd "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}"
       "${ARG_RANKS}" "${_preflags}"
    )
  endif()

  add_test(NAME "${name}" COMMAND ${cmd})
endfunction()
