package interface_adapter.gutenberg_import;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import javax.swing.SwingUtilities;
import org.junit.jupiter.api.Test;
import use_case.gutenberg_import.ImportOutputData;

class ImportPresenterTest {

    private static ImportOutputData successData() {
        return new ImportOutputData(1080, "A Modest Proposal", 19495,
                25000, 2, true);
    }

    @Test
    void successExposesCorpusSummaryAndNotifiesSwingListeners() throws Exception {
        ImportViewModel model = new ImportViewModel();
        ImportPresenter presenter = new ImportPresenter(model);
        AtomicInteger notifications = new AtomicInteger();
        AtomicBoolean alwaysOnEdt = new AtomicBoolean(true);
        model.addPropertyChangeListener(event -> {
            if (!"state".equals(event.getPropertyName())
                    || !SwingUtilities.isEventDispatchThread()) {
                alwaysOnEdt.set(false);
            }
            notifications.incrementAndGet();
        });

        SwingUtilities.invokeAndWait(() -> {
            model.beginImport("A Modest Proposal");
            presenter.prepareSuccessView(successData());
        });

        ImportViewModel.ImportState state = model.getState();
        assertEquals(ImportViewModel.Status.SUCCESS, state.status());
        assertTrue(state.successful());
        assertFalse(state.importing());
        assertTrue(state.message().contains("A Modest Proposal"));
        assertNotNull(state.result());
        assertEquals(1080, state.result().bookId());
        assertEquals("A Modest Proposal", state.result().title());
        assertEquals(19495, state.result().importedTextLength());
        assertEquals(25000, state.result().corpusTextLength());
        assertEquals(2, state.result().sourceCount());
        assertTrue(state.result().readyForTraining());
        assertEquals(2, notifications.get());
        assertTrue(alwaysOnEdt.get());
    }

    @Test
    void failureClearsOldSuccessAndShowsMessage() throws Exception {
        ImportViewModel model = new ImportViewModel();
        ImportPresenter presenter = new ImportPresenter(model);
        SwingUtilities.invokeAndWait(() -> {
            presenter.prepareSuccessView(successData());
            model.beginImport("A Modest Proposal");
            presenter.prepareFailView("This Gutenberg book is already in the corpus.");
        });
        ImportViewModel.ImportState state = model.getState();
        assertEquals(ImportViewModel.Status.ERROR, state.status());
        assertFalse(state.successful());
        assertFalse(state.importing());
        assertNull(state.result());
        assertTrue(state.message().contains("already in the corpus"));
    }

    @Test
    void blankFailureGetsUsefulFallbackMessage() throws Exception {
        ImportViewModel model = new ImportViewModel();
        ImportPresenter presenter = new ImportPresenter(model);
        SwingUtilities.invokeAndWait(() -> presenter.prepareFailView("   "));
        assertEquals(ImportViewModel.Status.ERROR, model.getState().status());
        assertTrue(model.getState().message().contains("Could not import"));
    }

    @Test
    void presenterInvokedFromWorkerNotifiesOnEventDispatchThread() throws Exception {
        ImportViewModel model = new ImportViewModel();
        ImportPresenter presenter = new ImportPresenter(model);
        CountDownLatch notified = new CountDownLatch(1);
        AtomicBoolean onEdt = new AtomicBoolean(false);
        model.addPropertyChangeListener(event -> {
            onEdt.set(SwingUtilities.isEventDispatchThread());
            notified.countDown();
        });
        Thread worker = new Thread(() -> presenter.prepareSuccessView(successData()));
        worker.start();
        worker.join(3000);
        assertTrue(notified.await(3, TimeUnit.SECONDS));
        assertTrue(onEdt.get());
        assertEquals(ImportViewModel.Status.SUCCESS, model.getState().status());
    }

    @Test
    void viewModelStartsIdleAndRemovesListeners() throws Exception {
        ImportViewModel model = new ImportViewModel();
        assertEquals(ImportViewModel.Status.IDLE, model.getState().status());
        assertFalse(model.getState().importing());
        AtomicInteger count = new AtomicInteger();
        java.beans.PropertyChangeListener listener = event -> count.incrementAndGet();
        model.addPropertyChangeListener(listener);
        SwingUtilities.invokeAndWait(() -> model.beginImport("Book"));
        model.removePropertyChangeListener(listener);
        SwingUtilities.invokeAndWait(() -> model.showError("Failure"));
        assertEquals(1, count.get());
    }
}
