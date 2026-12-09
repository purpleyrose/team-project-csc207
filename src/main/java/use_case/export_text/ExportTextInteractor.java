package use_case.export_text;

import java.io.IOException;
import java.nio.file.FileAlreadyExistsException;

/** Saves one snapshot through the writer and reports its outcome to the presenter. */
public final class ExportTextInteractor implements ExportTextInputBoundary {
    /** Saves the snapshot at the selected destination. */
    private final GeneratedTextWriter writer;
    /** Receives one result for each save request. */
    private final ExportTextOutputBoundary presenter;

    /**
     * Creates the export use case.
     *
     * @param writer the gateway that saves the displayed text
     * @param presenter the recipient of the save result
     */
    public ExportTextInteractor(GeneratedTextWriter writer, ExportTextOutputBoundary presenter) {
        this.writer = writer;
        this.presenter = presenter;
    }

    @Override
    public void execute(ExportTextInputData request) {
        ExportDestination destination = request.destination();
        try {
            writer.write(destination, request.displayedText());
        } catch (IOException | RuntimeException error) {
            String detail = error instanceof FileAlreadyExistsException
                    && !destination.overwriteApproved()
                    ? "A file with this name now exists. Choose another name or confirm "
                            + "replacement."
                    : error.getMessage();
            String message = "Could not save " + destination.path().getFileName() + ".";
            presenter.prepareFailureView(detail == null ? message : message + "\n" + detail);
            return;
        }
        presenter.prepareSuccessView();
    }
}
