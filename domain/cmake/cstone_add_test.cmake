function(cstone_add_test name)
  set(options "")
  set(one_value_args EXECUTABLE RANKS)
  set(multi_value_args ARGS)
  cmake_parse_arguments(
    ARG "${options}" "${one_value_args}" "${multi_value_args}" ${ARGN}
  )

  if(NOT ARG_RANKS)
    set(ARG_RANKS 1)
  endif()

  if(NOT ARG_EXECUTABLE)
    set(ARG_EXECUTABLE ${name})
  endif()

  if(TARGET ${ARG_EXECUTABLE}_test)
    set(_exe "$<TARGET_FILE:${ARG_EXECUTABLE}_test>")
  elseif(TARGET ${ARG_EXECUTABLE})
    set(_exe "$<TARGET_FILE:${ARG_EXECUTABLE}>")
  else()
    set(_exe "${ARG_EXECUTABLE}")
  endif()

  set(args "${ARG_UNPARSED_ARGUMENTS}" ${args})

  set(_script_location ${PROJECT_BINARY_DIR})

  set(cmd ${_exe})

  separate_arguments(_preflags UNIX_COMMAND "${MPIEXEC_PREFLAGS}")
  if(ARG_RANKS GREATER 1)
    list(PREPEND cmd "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}"
       "${ARG_RANKS}" "${_preflags}"
    )
  endif()

  add_test(NAME "${name}" COMMAND ${cmd} ${args})
endfunction()
