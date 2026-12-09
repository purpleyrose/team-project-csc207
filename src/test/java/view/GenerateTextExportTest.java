package view;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeFalse;
import static view.GenerateTextTestControls.onEdt;
import static view.GenerateTextTestControls.outputOf;
import static view.GenerateTextTestControls.requireControl;
import static view.GenerateTextTestControls.requireLabel;

import data_access.LocalGeneratedTextWriter;
import interface_adapter.export_text.ExportTextController;
import interface_adapter.export_text.ExportTextPresenter;
import interface_adapter.generate_text.GenerateTextController;
import interface_adapter.generate_text.GenerateTextPresenter;
import interface_adapter.generate_text.GenerateTextViewModel;
import java.awt.GraphicsEnvironment;
import java.awt.event.WindowEvent;
import java.io.IOException;
import java.nio.file.FileAlreadyExistsException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import javax.swing.JButton;
import javax.swing.JFrame;
import javax.swing.SwingUtilities;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import use_case.export_text.ExportDestination;
import use_case.export_text.ExportTextInteractor;
import use_case.export_text.GeneratedTextWriter;

/**
 * Exercises Save Output from the Generate tab, including cancellation, retry after
 * a write failure and closing the window while tokens are queued or a save is in progress.
 */
class GenerateTextExportTest {
    private static final String OUTPUT = "  To be\n🌙  ";
    private final CompletableFuture<String> reportedError = new CompletableFuture<>();

    @TempDir
    Path directory;

    /**
     * Builds a view on the Swing thread with completed output. The view returns
     * the supplied file choice and captures save errors without opening dialogs.
     *
     * @param choice the destination to return, or {@code null} to simulate cancellation
     * @param writer the writer to invoke when a destination is selected
     * @return the view with its Generate controller connected
     */
    private GenerateTextView completedView(ExportDestination choice, GeneratedTextWriter writer) {
        GenerateTextViewModel model = new GenerateTextViewModel();
        GenerateTextPresenter presenter = new GenerateTextPresenter(model);
        presenter.prepareProgressView(OUTPUT);
        presenter.prepareSuccessView();
        GenerateTextView view = new GenerateTextView(model) {
            @Override
            ExportDestination chooseOutputFile() {
                return choice;
            }

            @Override
            void showSaveError(String message) {
                reportedError.complete(message);
            }
        };
        ExportTextInteractor export = new ExportTextInteractor(writer,
                new ExportTextPresenter(model));
        view.setExportTextController(new ExportTextController(export));
        view.setGenerateTextController(new GenerateTextController(request -> { }));
        return view;
    }

    /**
     * Clicks Save Output on the Swing thread and observes when the button becomes available again.
     *
     * @param view the view with a destination ready to save
     * @return a future completed when Save Output is enabled again after the write
     */
    private static CompletableFuture<Void> clickSave(GenerateTextView view) {
        JButton save = requireControl(view, JButton.class, "Save Output");
        CompletableFuture<Void> readyAgain = new CompletableFuture<>();
        save.addPropertyChangeListener("enabled", event -> {
            if (Boolean.TRUE.equals(event.getNewValue())) {
                readyAgain.complete(null);
            }
        });
        save.doClick(0);
        return readyAgain;
    }

    @Test
    void cancellingLeavesOutputAvailableAndSkipsTheWriter() throws Exception {
        AtomicInteger attempts = new AtomicInteger();
        SwingUtilities.invokeAndWait(() -> {
            GenerateTextView view = completedView(null,
                    (choice, text) -> attempts.incrementAndGet());
            JButton save = requireControl(view, JButton.class, "Save Output");
            save.doClick(0);
            assertTrue(save.isEnabled());
            assertTrue(requireControl(view, JButton.class, "Generate").isEnabled());
            assertEquals(OUTPUT, outputOf(view).getText());
            assertEquals(0, attempts.get());
        });
    }

    @Test
    void slowFailedSaveKeepsItsTextForRetry() throws Exception {
        Path target = directory.resolve("continuation.txt");
        AtomicInteger attempts = new AtomicInteger();
        CompletableFuture<Void> release = new CompletableFuture<>();
        GenerateTextView view = onEdt(() -> completedView(ExportDestination.newFile(target),
                (choice, text) -> {
                    if (attempts.incrementAndGet() == 1) {
                        release.join();
                        throw new IOException("Disk full");
                    }
                    new LocalGeneratedTextWriter().write(choice, text);
                }));

        try {
            SwingUtilities.invokeAndWait(() -> {
                JButton generate = requireControl(view, JButton.class, "Generate");
                JButton save = requireControl(view, JButton.class, "Save Output");
                save.doClick(0);
                assertFalse(generate.isEnabled());
                assertFalse(save.isEnabled());
                generate.doClick(0);
                save.doClick(0);
                assertEquals(OUTPUT, outputOf(view).getText());
            });
        } finally {
            release.complete(null);
        }
        assertTrue(reportedError.get(5, TimeUnit.SECONDS).contains("Disk full"));
        CompletableFuture<Void> retried = onEdt(() -> {
            assertTrue(requireControl(view, JButton.class, "Generate").isEnabled());
            assertEquals(OUTPUT, outputOf(view).getText());
            return clickSave(view);
        });
        retried.get(5, TimeUnit.SECONDS);
        assertEquals(2, attempts.get());
        assertEquals(OUTPUT, Files.readString(target));
    }

    @Test
    void closingDuringPlaybackDiscardsUnseenTokens() throws Exception {
        assumeFalse(GraphicsEnvironment.isHeadless(), "Requires a Swing display");
        SwingUtilities.invokeAndWait(() -> {
            GenerateTextViewModel model = new GenerateTextViewModel();
            GenerateTextPresenter presenter = new GenerateTextPresenter(model);
            presenter.prepareProgressView("Visible");
            GenerateTextView view = new GenerateTextView(model);
            JFrame frame = new JFrame();
            try {
                frame.setContentPane(view);
                view.configureWindowClose(frame);
                frame.pack();
                presenter.prepareProgressView(" queued");
                presenter.prepareSuccessView();
                frame.dispatchEvent(new WindowEvent(frame, WindowEvent.WINDOW_CLOSING));
                assertFalse(frame.isDisplayable());
                requireLabel(view, "Stopped");
                assertEquals("Visible", outputOf(view).getText());
            } finally {
                frame.dispose();
            }
        });
    }

    @ParameterizedTest
    @ValueSource(booleans = {true, false})
    void closeDuringSaveWaitsForTheOutcome(boolean conflict) throws Exception {
        assumeFalse(GraphicsEnvironment.isHeadless(), "Requires a Swing display");
        Path target = directory.resolve("continuation.txt");
        CompletableFuture<Void> release = new CompletableFuture<>();
        AtomicInteger attempts = new AtomicInteger();
        GenerateTextView view = onEdt(() -> completedView(ExportDestination.newFile(target),
                (choice, text) -> {
                    release.join();
                    if (attempts.incrementAndGet() == 1 && conflict) {
                        throw new FileAlreadyExistsException(target.toString());
                    }
                    new LocalGeneratedTextWriter().write(choice, text);
                }));
        JFrame frame = onEdt(() -> {
            JFrame window = new JFrame();
            window.setContentPane(view);
            view.configureWindowClose(window);
            window.pack();
            window.setVisible(true);
            return window;
        });
        try {
            CompletableFuture<Void> firstSave = onEdt(() -> {
                final CompletableFuture<Void> ready = clickSave(view);
                frame.dispatchEvent(new WindowEvent(frame, WindowEvent.WINDOW_CLOSING));
                frame.dispatchEvent(new WindowEvent(frame, WindowEvent.WINDOW_CLOSING));
                assertTrue(frame.isShowing());
                return ready;
            });
            release.complete(null);
            firstSave.get(5, TimeUnit.SECONDS);
            assertEquals(conflict, onEdt(frame::isShowing));
            if (conflict) {
                assertTrue(reportedError.get(5, TimeUnit.SECONDS).contains("Choose another name"));
                onEdt(() -> clickSave(view)).get(5, TimeUnit.SECONDS);
                SwingUtilities.invokeAndWait(() -> {
                    assertTrue(frame.isShowing());
                    frame.dispatchEvent(new WindowEvent(frame, WindowEvent.WINDOW_CLOSING));
                    assertFalse(frame.isDisplayable());
                });
            }
            assertEquals(OUTPUT, Files.readString(target));
        } finally {
            release.complete(null);
            SwingUtilities.invokeAndWait(frame::dispose);
        }
    }
}
