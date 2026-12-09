package interface_adapter.gutenberg_import;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import entities.GutenbergBook;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import javax.swing.SwingUtilities;
import org.junit.jupiter.api.Test;
import use_case.gutenberg_import.ImportInputBoundary;
import use_case.gutenberg_import.ImportInputData;
import use_case.gutenberg_import.ImportOutputBoundary;
import use_case.gutenberg_import.ImportOutputData;

class ImportControllerTest {

    private static final GutenbergBook BOOK = new GutenbergBook(1080,
            "A Modest Proposal", List.of("Jonathan Swift"),
            Map.of("text/plain; charset=utf-8", "https://example.invalid/1080.txt"));

    @Test
    void passesCompleteMetadataOffSwingThreadAndBlocksOverlappingImports() throws Exception {
        ImportViewModel model = new ImportViewModel();
        ImportOutputBoundary presenter = new ImportPresenter(model);
        CountDownLatch entered = new CountDownLatch(1);
        CountDownLatch release = new CountDownLatch(1);
        CountDownLatch finished = new CountDownLatch(1);
        AtomicReference<ImportInputData> received = new AtomicReference<>();
        AtomicBoolean workerThread = new AtomicBoolean(false);
        AtomicBoolean firstStarted = new AtomicBoolean(false);
        AtomicBoolean secondStarted = new AtomicBoolean(true);

        model.addPropertyChangeListener(event -> {
            if (model.getState().successful()) {
                finished.countDown();
            }
        });
        ImportInputBoundary interactor = input -> {
            received.set(input);
            workerThread.set(!SwingUtilities.isEventDispatchThread());
            entered.countDown();
            try {
                if (!release.await(3, TimeUnit.SECONDS)) {
                    throw new IllegalStateException("test timed out");
                }
            } catch (InterruptedException exception) {
                Thread.currentThread().interrupt();
                throw new IllegalStateException(exception);
            }
            presenter.prepareSuccessView(new ImportOutputData(
                    input.getBook().getId(), input.getBook().getTitle(),
                    19495, 25000, 2, true));
        };

        ImportController controller = new ImportController(interactor, model);
        try {
            SwingUtilities.invokeAndWait(() -> firstStarted.set(controller.execute(
                    BOOK.getId(), BOOK.getTitle(), BOOK.getAuthors(), BOOK.getFormats())));
            assertTrue(firstStarted.get());
            assertTrue(entered.await(3, TimeUnit.SECONDS));
            SwingUtilities.invokeAndWait(() -> secondStarted.set(controller.execute(BOOK)));
            assertFalse(secondStarted.get());
            assertTrue(workerThread.get());
            GutenbergBook actual = received.get().getBook();
            assertEquals(1080, actual.getId());
            assertEquals("A Modest Proposal", actual.getTitle());
            assertEquals(List.of("Jonathan Swift"), actual.getAuthors());
            assertEquals(BOOK.getFormats(), actual.getFormats());
            assertTrue(model.getState().importing());
        } finally {
            release.countDown();
        }

        assertTrue(finished.await(3, TimeUnit.SECONDS));
        assertEquals(ImportViewModel.Status.SUCCESS, model.getState().status());
    }

    @Test
    void nullSelectionDoesNotStartImport() throws Exception {
        ImportViewModel model = new ImportViewModel();
        AtomicInteger calls = new AtomicInteger();
        ImportController controller = new ImportController(
                input -> calls.incrementAndGet(), model);

        SwingUtilities.invokeAndWait(() -> {
            assertFalse(controller.execute((GutenbergBook) null));
            assertFalse(controller.execute(1, null, List.of(), Map.of()));
        });
        assertEquals(0, calls.get());
        assertEquals(ImportViewModel.Status.ERROR, model.getState().status());
        assertTrue(model.getState().message().contains("Select a Gutenberg book"));
    }

    @Test
    void unexpectedInteractorExceptionIsShownAsFailure() throws Exception {
        ImportViewModel model = new ImportViewModel();
        CountDownLatch failed = new CountDownLatch(1);
        model.addPropertyChangeListener(event -> {
            if (model.getState().status() == ImportViewModel.Status.ERROR) {
                failed.countDown();
            }
        });
        ImportController controller = new ImportController(
                data -> {
                    throw new IllegalStateException("Unexpected download failure");
                }, model);
        SwingUtilities.invokeAndWait(() -> assertTrue(controller.execute(BOOK)));
        assertTrue(failed.await(3, TimeUnit.SECONDS));
        assertFalse(model.getState().importing());
        assertTrue(model.getState().message().contains("Unexpected download failure"));
    }

    @Test
    void controllerRequiresSwingEventDispatchThread() {
        ImportController controller = new ImportController(data -> {
        }, new ImportViewModel());
        assertThrows(IllegalStateException.class, () -> controller.execute(BOOK));
    }

    @Test
    void canStartAnotherImportAfterPreviousOneCompletes() throws Exception {
        ImportViewModel model = new ImportViewModel();
        ImportOutputBoundary presenter = new ImportPresenter(model);
        AtomicInteger calls = new AtomicInteger();
        CountDownLatch completed = new CountDownLatch(2);
        model.addPropertyChangeListener(event -> {
            if (model.getState().successful()) {
                completed.countDown();
            }
        });
        ImportController controller = new ImportController(input -> {
            calls.incrementAndGet();
            presenter.prepareSuccessView(new ImportOutputData(
                    input.getBook().getId(), input.getBook().getTitle(), 10, 30, 2, false));
        }, model);
        SwingUtilities.invokeAndWait(() -> assertTrue(controller.execute(BOOK)));
        // Wait for the first presentation update before starting another import.
        for (int attempt = 0; attempt < 30 && completed.getCount() == 2; attempt++) {
            Thread.sleep(50);
        }
        assertEquals(1L, completed.getCount());
        SwingUtilities.invokeAndWait(() -> assertTrue(controller.execute(BOOK)));
        assertTrue(completed.await(3, TimeUnit.SECONDS));
        assertEquals(2, calls.get());
    }
}
