package use_case.gutenberg_search;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import entities.GutenbergBook;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

/** Offline unit tests; no network or fake Gutenberg text resources required. */
class SearchInteractorTest {
    private StubSearchDataAccessObject dataAccessObject;
    private RecordingPresenter presenter;
    private SearchInputBoundary interactor;

    @BeforeEach
    void setUp() {
        dataAccessObject = new StubSearchDataAccessObject();
        presenter = new RecordingPresenter();
        interactor = new SearchInteractor(dataAccessObject, presenter);
    }

    @Test
    void returnsBookMetadataAndPassesFiltersToDataAccess() {
        dataAccessObject.response = List.of(new GutenbergBook(
                900002, "Hamlet", List.of("Shakespeare, William"),
                Map.of("text/plain; charset=utf-8", "https://example.invalid/hamlet.txt")));

        interactor.execute(new SearchInputData("  Shakespeare  ", 1500, 1750, false));

        assertEquals("Shakespeare", dataAccessObject.query);
        assertEquals(1500, dataAccessObject.startYear.intValue());
        assertEquals(1750, dataAccessObject.endYear.intValue());
        assertFalse(dataAccessObject.bySubject);
        assertNull(presenter.error);
        assertNotNull(presenter.output);
        assertEquals(1, presenter.output.getBooks().size());
        SearchBookOutputData book = presenter.output.getBooks().get(0);
        assertEquals(900002, book.getId());
        assertEquals("Hamlet", book.getTitle());
        assertEquals(List.of("Shakespeare, William"), book.getAuthors());
        assertEquals("https://example.invalid/hamlet.txt",
                book.getFormats().get("text/plain; charset=utf-8"));
    }

    @Test
    void supportsSubjectSearchAndOptionalYears() {
        interactor.execute(new SearchInputData("tragedy", null, null, true));
        assertEquals("tragedy", dataAccessObject.query);
        assertTrue(dataAccessObject.bySubject);
        assertNull(dataAccessObject.startYear);
        assertNull(dataAccessObject.endYear);
        assertNotNull(presenter.output);
    }

    @Test
    void emptyResultsAreSuccessful() {
        interactor.execute(new SearchInputData("nothing-matches", null, null, false));
        assertNotNull(presenter.output);
        assertTrue(presenter.output.getBooks().isEmpty());
        assertNull(presenter.error);
    }

    @Test
    void reportsDataAccessFailure() {
        dataAccessObject.failure = new SearchDataAccessException("service unavailable");
        interactor.execute(new SearchInputData("Hamlet", null, null, false));
        assertNull(presenter.output);
        assertTrue(presenter.error.contains("service unavailable"));
    }

    @Test
    void rejectsInvalidYearRangeBeforeSearching() {
        interactor.execute(new SearchInputData("Shakespeare", 1750, 1500, false));
        assertEquals(0, dataAccessObject.calls);
        assertNull(presenter.output);
        assertTrue(presenter.error.contains("Start year"));
    }

    @Test
    void permitsBlankQueryForYearOnlySearch() {
        interactor.execute(new SearchInputData(null, 1500, 1750, false));
        assertEquals("", dataAccessObject.query);
        assertEquals(1, dataAccessObject.calls);
        assertNotNull(presenter.output);
    }

    @Test
    void rejectsMissingInput() {
        interactor.execute(null);
        assertEquals(0, dataAccessObject.calls);
        assertNotNull(presenter.error);
    }

    @Test
    void rejectsNullListFromBrokenDataAccessImplementation() {
        dataAccessObject.response = null;
        interactor.execute(new SearchInputData("test", null, null, false));
        assertNull(presenter.output);
        assertNotNull(presenter.error);
    }

    private static final class StubSearchDataAccessObject implements SearchDataAccessInterface {
        private List<GutenbergBook> response = List.of();
        private SearchDataAccessException failure;
        private String query;
        private Integer startYear;
        private Integer endYear;
        private boolean bySubject;
        private int calls;

        @Override
        public List<GutenbergBook> searchBooks(String query, Integer startYear,
                                                Integer endYear, boolean bySubject) {
            calls++;
            this.query = query;
            this.startYear = startYear;
            this.endYear = endYear;
            this.bySubject = bySubject;
            if (failure != null) {
                throw failure;
            }
            return response;
        }
    }

    private static final class RecordingPresenter implements SearchOutputBoundary {
        private SearchOutputData output;
        private String error;

        @Override
        public void prepareSuccessView(SearchOutputData outputData) {
            output = outputData;
        }

        @Override
        public void prepareFailView(String errorMessage) {
            error = errorMessage;
        }
    }
}
