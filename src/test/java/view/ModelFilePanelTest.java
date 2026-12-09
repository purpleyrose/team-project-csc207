package view;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static view.GenerateTextTestControls.onEdt;
import static view.GenerateTextTestControls.requireControl;

import interface_adapter.save_load_model.LoadModelPresenter;
import interface_adapter.save_load_model.SaveLoadModelController;
import interface_adapter.save_load_model.SaveLoadModelViewModel;
import interface_adapter.save_load_model.SaveModelPresenter;
import java.io.File;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import javax.swing.JButton;
import javax.swing.JLabel;
import javax.swing.SwingUtilities;
import org.junit.jupiter.api.Test;
import use_case.save_load_model.LoadModelOutputData;
import use_case.save_load_model.SaveModelOutputData;

/**
 * Drives the Save Model and Load Model buttons with the real controller and presenters.
 * Stand-in interactors report results, and the file dialogs are replaced, so no window opens.
 */
class ModelFilePanelTest {

    private final Path chosen = Path.of("models", "hamlet.tgsw");
    private final SaveLoadModelViewModel viewModel = new SaveLoadModelViewModel();
    private final SaveModelPresenter savePresenter = new SaveModelPresenter(viewModel);
    private final LoadModelPresenter loadPresenter = new LoadModelPresenter(viewModel);
    private final List<String> calls = Collections.synchronizedList(new ArrayList<>());
    private final List<String> errors = new ArrayList<>();
    /** Completed by an interactor once it has reported its result. */
    private final CompletableFuture<Void> reported = new CompletableFuture<>();
    /** Holds an interactor until the test releases it, when {@link #hold} is set. */
    private final CountDownLatch release = new CountDownLatch(1);
    private volatile boolean hold;
    private volatile String saveFailure;
    private Path toChoose = chosen;

    private final SaveLoadModelController controller = new SaveLoadModelController(
            request -> {
                calls.add("save " + request.path());
                awaitRelease();
                if (saveFailure == null) {
                    savePresenter.prepareSuccessView(new SaveModelOutputData("hamlet.tgsw"));
                } else {
                    savePresenter.prepareFailureView(saveFailure);
                }
                reported.complete(null);
            },
            request -> {
                calls.add("load " + request.path());
                loadPresenter.prepareSuccessView(new LoadModelOutputData("hamlet.tgsw",
                        "transformer", 65, 32));
                reported.complete(null);
            });

    private void awaitRelease() {
        if (hold) {
            try {
                assertTrue(release.await(5, TimeUnit.SECONDS));
            } catch (InterruptedException error) {
                Thread.currentThread().interrupt();
            }
        }
    }

    private ModelFilePanel panel() throws Exception {
        return onEdt(() -> {
            ModelFilePanel panel = new ModelFilePanel(viewModel) {
                @Override
                Path chooseSaveFile() {
                    return toChoose;
                }

                @Override
                Path chooseLoadFile() {
                    return toChoose;
                }

                @Override
                void showError(String message) {
                    errors.add(message);
                }
            };
            panel.setController(controller);
            return panel;
        });
    }

    /** Waits for the interactor to report, then for the panel to show the result. */
    private void awaitResult() throws Exception {
        reported.get(5, TimeUnit.SECONDS);
        SwingUtilities.invokeAndWait(() -> { });
    }

    private static String statusText(ModelFilePanel panel) throws Exception {
        return onEdt(() -> ((JLabel) panel.getComponent(0)).getText());
    }

    @Test
    void buttonsStayDisabledUntilControllerIsSet() throws Exception {
        ModelFilePanel panel = onEdt(() -> new ModelFilePanel(viewModel));

        assertFalse(onEdt(() -> requireControl(panel, JButton.class, "Save Model").isEnabled()));
        assertFalse(onEdt(() -> requireControl(panel, JButton.class, "Load Model").isEnabled()));
    }

    @Test
    void savesToTheChosenFileAndShowsTheResult() throws Exception {
        ModelFilePanel panel = panel();

        SwingUtilities.invokeAndWait(
                () -> requireControl(panel, JButton.class, "Save Model").doClick(0));
        awaitResult();

        assertEquals(List.of("save " + chosen), calls);
        assertEquals("Saved model to hamlet.tgsw.", statusText(panel));
        assertEquals(List.of(), errors);
    }

    @Test
    void loadsTheChosenFileAndSummarisesTheModel() throws Exception {
        ModelFilePanel panel = panel();

        SwingUtilities.invokeAndWait(
                () -> requireControl(panel, JButton.class, "Load Model").doClick(0));
        awaitResult();

        assertEquals(List.of("load " + chosen), calls);
        assertEquals("Loaded hamlet.tgsw: transformer model, 65 tokens, context length 32.",
                statusText(panel));
    }

    @Test
    void disablesBothButtonsWhileRequestRuns() throws Exception {
        hold = true;
        ModelFilePanel panel = panel();

        SwingUtilities.invokeAndWait(
                () -> requireControl(panel, JButton.class, "Save Model").doClick(0));

        assertEquals("Saving hamlet.tgsw…", statusText(panel));
        assertFalse(onEdt(() -> requireControl(panel, JButton.class, "Save Model").isEnabled()));
        assertFalse(onEdt(() -> requireControl(panel, JButton.class, "Load Model").isEnabled()));

        release.countDown();
        awaitResult();
        assertTrue(onEdt(() -> requireControl(panel, JButton.class, "Save Model").isEnabled()));
        assertTrue(onEdt(() -> requireControl(panel, JButton.class, "Load Model").isEnabled()));
    }

    @Test
    void showsTheFirstLineOfFailureAndTheWholeMessageInDialog() throws Exception {
        saveFailure = "Could not save hamlet.tgsw.\nDisk full";
        ModelFilePanel panel = panel();

        SwingUtilities.invokeAndWait(
                () -> requireControl(panel, JButton.class, "Save Model").doClick(0));
        awaitResult();

        assertEquals("Could not save hamlet.tgsw.", statusText(panel));
        assertEquals(List.of(saveFailure), errors);
        assertTrue(onEdt(() -> requireControl(panel, JButton.class, "Save Model").isEnabled()));
    }

    @Test
    void cancellingTheDialogDoesNothing() throws Exception {
        toChoose = null;
        ModelFilePanel panel = panel();

        SwingUtilities.invokeAndWait(() -> {
            requireControl(panel, JButton.class, "Save Model").doClick(0);
            requireControl(panel, JButton.class, "Load Model").doClick(0);
        });

        assertEquals(List.of(), calls);
        assertEquals("", statusText(panel));
        assertTrue(onEdt(() -> requireControl(panel, JButton.class, "Save Model").isEnabled()));
    }

    @Test
    void addsTheModelExtensionOnlyWhenItIsMissing() {
        File folder = new File("models");

        assertEquals(new File(folder, "hamlet.tgsw").toPath(),
                ModelFilePanel.withExtension(new File(folder, "hamlet")));
        assertEquals(new File(folder, "hamlet.TGSW").toPath(),
                ModelFilePanel.withExtension(new File(folder, "hamlet.TGSW")));
        assertEquals(new File(folder, "hamlet.txt.tgsw").toPath(),
                ModelFilePanel.withExtension(new File(folder, "hamlet.txt")));
    }
}
