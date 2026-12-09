package use_case.gutenberg_search;

import entities.GutenbergBook;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/** Searches for Gutenberg books without depending on HTTP, JSON, or the UI. */
public class SearchInteractor implements SearchInputBoundary {
    private final SearchDataAccessInterface searchDataAccessInterface;
    private final SearchOutputBoundary presenter;

    /**
     * Creates a search interactor.
     *
     * @param searchDataAccessInterface the catalogue to search
     * @param presenter output boundary for search results and errors
     * @throws NullPointerException if any argument is null
     */
    public SearchInteractor(SearchDataAccessInterface searchDataAccessInterface,
                            SearchOutputBoundary presenter) {
        this.searchDataAccessInterface = Objects.requireNonNull(searchDataAccessInterface);
        this.presenter = Objects.requireNonNull(presenter);
    }

    @Override
    public void execute(SearchInputData inputData) {
        if (inputData == null) {
            presenter.prepareFailView("Search details are required.");
            return;
        }

        Integer startYear = inputData.getAuthorYearStart();
        Integer endYear = inputData.getAuthorYearEnd();
        if (startYear != null && endYear != null && startYear > endYear) {
            presenter.prepareFailView("Start year must not exceed end year.");
            return;
        }

        String query = inputData.getQuery() == null
                ? "" : inputData.getQuery().trim();

        try {
            List<GutenbergBook> found = searchDataAccessInterface.searchBooks(
                    query, startYear, endYear, inputData.isBySubject());
            if (found == null) {
                presenter.prepareFailView("The book search returned an invalid result.");
                return;
            }

            List<SearchBookOutputData> books = new ArrayList<>();
            for (GutenbergBook book : found) {
                books.add(new SearchBookOutputData(
                        book.getId(), book.getTitle(),
                        book.getAuthors(), book.getFormats()));
            }
            // Empty results are a valid successful search; the presenter decides how to display
            // them.
            presenter.prepareSuccessView(new SearchOutputData(books));
        } catch (SearchDataAccessException | IllegalArgumentException exception) {
            presenter.prepareFailView("Could not search Project Gutenberg: "
                    + exception.getMessage());
        }
    }
}
