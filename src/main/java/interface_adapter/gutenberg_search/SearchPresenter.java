package interface_adapter.gutenberg_search;

import use_case.gutenberg_search.SearchBookOutputData;
import use_case.gutenberg_search.SearchOutputBoundary;
import use_case.gutenberg_search.SearchOutputData;

import javax.swing.SwingUtilities;
import java.util.List;
import java.util.Objects;

/** Converts use-case search results into observable Swing presentation state. */
public class SearchPresenter implements SearchOutputBoundary {
    private final SearchViewModel viewModel;

    public SearchPresenter(SearchViewModel viewModel) {
        this.viewModel = Objects.requireNonNull(viewModel);
    }

    @Override
    public void prepareSuccessView(SearchOutputData outputData) {
        Objects.requireNonNull(outputData, "outputData");
        List<SearchViewModel.BookResult> books = outputData.getBooks().stream()
                .map(this::toBookResult)
                .toList();
        onEventDispatchThread(() -> viewModel.showResults(books));
    }

    @Override
    public void prepareFailView(String error) {
        String message = error == null || error.isBlank()
                ? "Could not search Project Gutenberg."
                : error;
        onEventDispatchThread(() -> viewModel.showError(message));
    }

    private SearchViewModel.BookResult toBookResult(SearchBookOutputData book) {
        return new SearchViewModel.BookResult(
                book.getId(), book.getTitle(), book.getAuthors(), book.getFormats());
    }

    private void onEventDispatchThread(Runnable update) {
        if (SwingUtilities.isEventDispatchThread()) {
            update.run();
        } else {
            SwingUtilities.invokeLater(update);
        }
    }
}
