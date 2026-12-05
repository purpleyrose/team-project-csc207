package use_case.export_text;

/** Reports the outcome of an export to the Generate screen. */
public interface ExportTextOutputBoundary {
    /** Reports that writing the selected file succeeded. */
    void prepareSuccessView();

    /**
     * Reports that the file could not be saved.
     *
     * @param message the failure to show alongside the user's existing output
     */
    void prepareFailureView(String message);
}
