package interface_adapter.gutenberg_search;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;
import javax.swing.SwingUtilities;
import org.junit.jupiter.api.Test;
import use_case.gutenberg_search.SearchInputBoundary;
import use_case.gutenberg_search.SearchInputData;
import use_case.gutenberg_search.SearchOutputBoundary;
import use_case.gutenberg_search.SearchOutputData;

class SearchControllerTest {

    @Test
    void forwardsParametersOnBackgroundThreadAndRejectsOverlappingSearch() throws Exception {
        SearchViewModel model = new SearchViewModel();
        SearchOutputBoundary presenter = new SearchPresenter(model);
        CountDownLatch entered = new CountDownLatch(1);
        CountDownLatch release = new CountDownLatch(1);
        CountDownLatch completed = new CountDownLatch(1);
        AtomicReference<SearchInputData> received = new AtomicReference<>();
        AtomicBoolean backgroundThread = new AtomicBoolean();

        model.addPropertyChangeListener(event -> {
            if (!model.getState().searching() && !model.getState().message().isBlank()) {
                completed.countDown();
            }
        });
        SearchInputBoundary interactor = data -> {
            received.set(data);
            backgroundThread.set(!SwingUtilities.isEventDispatchThread());
            entered.countDown();
            try {
                if (!release.await(3, TimeUnit.SECONDS)) {
                    throw new IllegalStateException("test timed out");
                }
            } catch (InterruptedException exception) {
                Thread.currentThread().interrupt();
                throw new IllegalStateException(exception);
            }
            presenter.prepareSuccessView(new SearchOutputData(List.of()));
        };
        SearchController controller = new SearchController(interactor, model);
        AtomicBoolean firstStarted = new AtomicBoolean();
        AtomicBoolean secondStarted = new AtomicBoolean(true);
        try {
            SwingUtilities.invokeAndWait(() -> firstStarted.set(
                    controller.execute("Shakespeare", 1500, 1750, true)));
            assertTrue(firstStarted.get());
            assertTrue(entered.await(3, TimeUnit.SECONDS));
            SwingUtilities.invokeAndWait(() -> secondStarted.set(
                    controller.execute("Hamlet", null, null, false)));
            assertFalse(secondStarted.get());
            assertTrue(backgroundThread.get());
            assertEquals("Shakespeare", received.get().getQuery());
            assertEquals(1500, received.get().getAuthorYearStart());
            assertEquals(1750, received.get().getAuthorYearEnd());
            assertTrue(received.get().isBySubject());
        } finally {
            release.countDown();
        }
        assertTrue(completed.await(3, TimeUnit.SECONDS));
        assertFalse(model.getState().searching());
    }

    @Test
    void unexpectedInteractorExceptionIsShownAsFailure() throws Exception {
        SearchViewModel model = new SearchViewModel();
        CountDownLatch failed = new CountDownLatch(1);
        model.addPropertyChangeListener(event -> {
            if (model.getState().message().contains("Unexpected test failure")) {
                failed.countDown();
            }
        });
        SearchController controller = new SearchController(
                data -> {
                    throw new IllegalStateException("Unexpected test failure");
                }, model);
        SwingUtilities.invokeAndWait(() -> assertTrue(controller.execute("x", null, null, false)));
        assertTrue(failed.await(3, TimeUnit.SECONDS));
        assertFalse(model.getState().searching());
    }
}
