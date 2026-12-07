package use_case.gutenberg_import;

/** Input boundary for importing a selected Project Gutenberg book into the active corpus. */
public interface ImportInputBoundary {
    void execute(ImportInputData inputData);
}
