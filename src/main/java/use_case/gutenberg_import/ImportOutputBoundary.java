package use_case.gutenberg_import;

/** Presenter boundary for reporting import success or failure. */
public interface ImportOutputBoundary {
    void prepareSuccessView(ImportOutputData outputData);

    void prepareFailView(String error);
}
