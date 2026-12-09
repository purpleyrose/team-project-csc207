package use_case.gutenberg_import;

/** Presenter boundary for reporting import success or failure. */
public interface ImportOutputBoundary {
    /**
     * Presents a successful import.
     *
     * @param outputData summary of the imported book and updated corpus
     */
    void prepareSuccessView(ImportOutputData outputData);

    /**
     * Presents a failed import.
     *
     * @param error a message describing why the import failed
     */
    void prepareFailView(String error);
}
