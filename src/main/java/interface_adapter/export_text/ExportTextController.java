package interface_adapter.export_text;

import use_case.export_text.ExportDestination;
import use_case.export_text.ExportTextInputBoundary;
import use_case.export_text.ExportTextInputData;

/** Submits Save Output requests without blocking the Swing event dispatch thread. */
public final class ExportTextController {
    /** Executes accepted saves on the export worker. */
    private final ExportTextInputBoundary interactor;

    /**
     * Connects the controller to the export use case.
     *
     * @param interactor the input boundary that handles the request
     */
    public ExportTextController(ExportTextInputBoundary interactor) {
        this.interactor = interactor;
    }

    /**
     * Starts a background export of the text captured by the view.
     *
     * @param destination the selected path and overwrite decision
     * @param displayedText the continuation visible at the Save Output click
     */
    public void execute(ExportDestination destination, String displayedText) {
        ExportTextInputData request = new ExportTextInputData(destination, displayedText);
        Thread.startVirtualThread(() -> interactor.execute(request));
    }
}
