package interface_adapter.gutenberg_search;

import java.util.Objects;
import java.util.concurrent.ExecutionException;
import javax.swing.SwingUtilities;
import javax.swing.SwingWorker;
import use_case.gutenberg_search.SearchInputBoundary;
import use_case.gutenberg_search.SearchInputData;

/**
 * Receives the Corpus screen's search parameters and starts the search use case.
 * Network I/O runs outside Swing's event dispatch thread to keep the UI responsive.
 */
public class SearchController {
    private final SearchInputBoundary searchInputBoundary;
    private final SearchViewModel viewModel;

    /**
     * Creates a controller for the Gutenberg search use case.
     *
     * @param searchInputBoundary the search use case to run
     * @param viewModel the view model that tracks search progress
     */
    public SearchController(SearchInputBoundary searchInputBoundary,
                            SearchViewModel viewModel) {
        this.searchInputBoundary = Objects.requireNonNull(searchInputBoundary);
        this.viewModel = Objects.requireNonNull(viewModel);
    }

    /**
     * Starts a search, returning false if another search is already underway.
     *
     * <p>Call this method from a Swing event handler (the event dispatch thread).
     * Null year bounds mean no limit. A blank query is valid for year-only searches.</p>
     *
     * @return true if the search was started, false if a search is already running
     */
    public boolean execute(String query, Integer authorYearStart,
                           Integer authorYearEnd, boolean bySubject) {
        if (!SwingUtilities.isEventDispatchThread()) {
            throw new IllegalStateException(
                    "SearchController.execute must run on the Swing event dispatch thread.");
        }
        if (viewModel.getState().searching()) {
            return false;
        }

        SearchInputData inputData = new SearchInputData(
                query, authorYearStart, authorYearEnd, bySubject);
        viewModel.beginSearch();

        new SwingWorker<Void, Void>() {
            @Override
            protected Void doInBackground() {
                searchInputBoundary.execute(inputData);
                return null;
            }

            @Override
            protected void done() {
                try {
                    get();
                } catch (InterruptedException exception) {
                    Thread.currentThread().interrupt();
                    viewModel.showError("Gutenberg search was interrupted.");
                } catch (ExecutionException exception) {
                    Throwable cause = exception.getCause();
                    String detail = cause == null || cause.getMessage() == null
                            ? "An unexpected error occurred."
                            : cause.getMessage();
                    viewModel.showError("Could not search Project Gutenberg: " + detail);
                }
            }
        }.execute();
        return true;
    }
}
