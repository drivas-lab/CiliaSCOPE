"""Command-line entry points over the headless core.

``_dispatcher`` and ``verbs/`` are the ``ciliascope`` command, whose verbs
answer in YAML for scripts to parse. A verb parses arguments, calls the
headless core, and turns the result or refusal into output and an exit code;
the work itself lives in the core.

``tools/`` holds standalone commands for checking
incoming packages, updating the application, registering models, and
preparing cohorts. The cohort preparation command runs the measurement
program in a child process.
"""
