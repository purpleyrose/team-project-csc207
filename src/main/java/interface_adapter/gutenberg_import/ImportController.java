package interface_adapter.gutenberg_import;

import entities.GutenbergBook;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.ExecutionException;
import javax.swing.SwingUtilities;
import javax.swing.SwingWorker;
import use_case.gutenberg_import.ImportInputBoundary;
import use_case.gutenberg_import.ImportInputData;

/**
 * Receives a book selected in the Gutenberg search results and starts its import.
 * Downloads must not block Swing's event dispatch thread.
 */
public class ImportController {
    private final ImportInputBoundary importInputBoundary;
    private final ImportViewModel viewModel;

    /**
     * Creates a controller for the Gutenberg import use case.
     *
     * @param importInputBoundary the import use case to run
     * @param viewModel the view model that tracks import progress
     */
    public ImportController(ImportInputBoundary importInputBoundary,
                            ImportViewModel viewModel) {
        this.importInputBoundary =
                Objects.requireNonNull(importInputBoundary, "importInputBoundary");
        this.viewModel = Objects.requireNonNull(viewModel, "viewModel");
    }

    /**
     * Convenient entry point for the future GutenbergImportPanel.
     * Pass the id(), title(), authors(), and formats() of the selected
     * SearchViewModel.BookResult; no second Gutendex lookup is required.
     *
     * @return true if an import was started, false if busy or no valid selection
     */
    public boolean execute(int bookId, String title,
                           List<String> authors, Map<String, String> formats) {
        if (title == null || authors == null || formats == null) {
            return execute((GutenbergBook) null);
        }
        return execute(new GutenbergBook(bookId, title, authors, formats));
    }

    /**
     * Starts one import, rejecting overlapping requests.
     * Call from a Swing event handler on the event dispatch thread.
     */
    public boolean execute(GutenbergBook selectedBook) {
        if (!SwingUtilities.isEventDispatchThread()) {
            throw new IllegalStateException(
                    "ImportController.execute must run on the Swing event dispatch thread.");
        }
        if (viewModel.getState().importing()) {
            return false;
        }
        if (selectedBook == null) {
            viewModel.showError("Select a Gutenberg book to import.");
            return false;
        }

        ImportInputData inputData = new ImportInputData(selectedBook);
        viewModel.beginImport(selectedBook.getTitle());

        new SwingWorker<Void, Void>() {
            @Override
            protected Void doInBackground() {
                importInputBoundary.execute(inputData);
                return null;
            }

            @Override
            protected void done() {
                try {
                    get();
                } catch (InterruptedException exception) {
                    Thread.currentThread().interrupt();
                    viewModel.showError("Gutenberg import was interrupted.");
                } catch (ExecutionException exception) {
                    Throwable cause = exception.getCause();
                    String detail = cause == null || cause.getMessage() == null
                            ? "An unexpected error occurred."
                            : cause.getMessage();
                    viewModel.showError("Could not import the Gutenberg book: " + detail);
                }
            }
        }.execute();
        return true;
    }
}
