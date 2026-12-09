package use_case.gutenberg_import;

/** Input boundary for importing a selected Project Gutenberg book into the active corpus. */
public interface ImportInputBoundary {
    /**
     * Imports the book described by the input data.
     *
     * @param inputData the selected book to import
     */
    void execute(ImportInputData inputData);
}
