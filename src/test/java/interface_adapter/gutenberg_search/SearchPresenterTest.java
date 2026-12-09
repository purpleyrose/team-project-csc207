package interface_adapter.gutenberg_search;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;
import javax.swing.SwingUtilities;
import org.junit.jupiter.api.Test;
import use_case.gutenberg_search.SearchBookOutputData;
import use_case.gutenberg_search.SearchOutputData;

class SearchPresenterTest {

    @Test
    void successPreservesBookMetadataForLaterImport() throws Exception {
        SearchViewModel model = new SearchViewModel();
        SearchPresenter presenter = new SearchPresenter(model);
        AtomicInteger notifications = new AtomicInteger();
        model.addPropertyChangeListener(event -> {
            assertEquals("state", event.getPropertyName());
            assertTrue(SwingUtilities.isEventDispatchThread());
            notifications.incrementAndGet();
        });

        SwingUtilities.invokeAndWait(() -> {
            model.beginSearch();
            presenter.prepareSuccessView(new SearchOutputData(List.of(
                    new SearchBookOutputData(1080, "A Modest Proposal",
                            List.of("Swift, Jonathan"),
                            Map.of("text/plain; charset=utf-8", "https://example.invalid/1080.txt"))
            )));
        });

        SearchViewModel.SearchState state = model.getState();
        assertFalse(state.searching());
        assertEquals("1 book found.", state.message());
        assertEquals(1, state.books().size());
        SearchViewModel.BookResult book = state.books().get(0);
        assertEquals(1080, book.id());
        assertEquals("A Modest Proposal", book.title());
        assertEquals(List.of("Swift, Jonathan"), book.authors());
        assertEquals("https://example.invalid/1080.txt",
                book.formats().get("text/plain; charset=utf-8"));
        assertTrue(book.hasPlainTextFormat());
        assertEquals(2, notifications.get());
        assertThrows(UnsupportedOperationException.class,
                () -> state.books().add(book));
    }

    @Test
    void emptyResultsAreSuccessfulAndClearOldResults() throws Exception {
        SearchViewModel model = new SearchViewModel();
        SearchPresenter presenter = new SearchPresenter(model);
        SwingUtilities.invokeAndWait(() -> {
            presenter.prepareSuccessView(new SearchOutputData(List.of(
                    new SearchBookOutputData(1, "Old book", List.of(), Map.of()))));
            model.beginSearch();
            presenter.prepareSuccessView(new SearchOutputData(List.of()));
        });
        assertTrue(model.getState().books().isEmpty());
        assertEquals("No books found.", model.getState().message());
        assertFalse(model.getState().searching());
    }

    @Test
    void failureShowsMessageAndClearsStaleResults() throws Exception {
        SearchViewModel model = new SearchViewModel();
        SearchPresenter presenter = new SearchPresenter(model);
        SwingUtilities.invokeAndWait(() -> {
            presenter.prepareSuccessView(new SearchOutputData(List.of(
                    new SearchBookOutputData(1, "Old book", List.of(), Map.of()))));
            model.beginSearch();
            presenter.prepareFailView("Gutendex unavailable");
        });
        assertTrue(model.getState().books().isEmpty());
        assertEquals("Gutendex unavailable", model.getState().message());
        assertFalse(model.getState().searching());
    }

    @Test
    void backgroundPresenterCallbacksNotifyListenersOnEventDispatchThread() throws Exception {
        SearchViewModel model = new SearchViewModel();
        SearchPresenter presenter = new SearchPresenter(model);
        java.util.concurrent.CountDownLatch latch = new java.util.concurrent.CountDownLatch(1);
        model.addPropertyChangeListener(event -> {
            if (event.getPropertyName().equals("state")) {
                assertTrue(SwingUtilities.isEventDispatchThread());
                latch.countDown();
            }
        });
        Thread worker = new Thread(() -> presenter.prepareFailView("Unavailable"));
        worker.start();
        worker.join(3000);
        assertTrue(latch.await(3, java.util.concurrent.TimeUnit.SECONDS));
        assertEquals("Unavailable", model.getState().message());
    }

    @Test
    void resultReportsWhetherPlainTextIsAvailable() {
        SearchViewModel.BookResult epubOnly = new SearchViewModel.BookResult(
                1, "Example", List.of(), Map.of("application/epub+zip", "https://example.invalid/book"));
        assertFalse(epubOnly.hasPlainTextFormat());
    }
}
