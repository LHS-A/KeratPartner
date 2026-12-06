# Paper-to-code decisions and limits

The manuscript specifies the mathematical objectives and many protocol
parameters but does not release its raw patient data, segmentation teacher,
annotated regions, reviewed knowledge base, exact DINOv3 continuation recipe,
the official starting checkpoint identifier, or optimizer schedules beyond
their stated peak values. All such inputs must be supplied to run the paper's
full-scale experiments. These examples are deliberately fictional.

* DINOv3 continuation invokes the **official** repository; the original
  student-teacher, iBOT and regularization losses are not approximated here.
  The paper's 50-epoch, 384-pixel continuation requires a compatible official
  config and licensed weight file. No full-scale pretraining has been run.
* The paper defines CNFD as the number of *main* fibers but provides no
  tracing/root-assignment rule for a binary nerve mask. The current function
  counts connected components and must be replaced with the original tracing
  definition before interpreting CNFD as a reproduced paper measurement.
* The paper describes cell instances, dendritic field area and dendrite-tip
  count but does not publish soma/dendrite separation or instance-tracing
  details. The current cell descriptors operate on supplied integer instance
  masks and use component area and skeleton endpoints. These choices are
  operational approximations, not author-equivalent measurements.
* The threshold calibration, cluster count selection, expert review,
  conflict adjudication and textual equivalence verification require
  independently recorded clinical inputs. The code never manufactures them.
* The shape of official DINOv3 `forward_features` is checked at runtime.
  Layer-skips and the exact decoder channel layout are not fully specified
  in the PDF and cannot be asserted as author-identical.
* The externally repeated five models share the same patients. Paired
  resampling must draw/swap once per patient across repeats, as implemented
  by the statistical functions; external repetition is not five independent
  external cohorts.

This is a research implementation in progress. The README and test log
describe only validations actually performed. It is not a claim of exact
numerical replication of unpublished experiments.
