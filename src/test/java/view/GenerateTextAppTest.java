package view;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeFalse;
import static view.GenerateTextTestControls.field;
import static view.GenerateTextTestControls.findControl;
import static view.GenerateTextTestControls.onEdt;
import static view.GenerateTextTestControls.outputOf;
import static view.GenerateTextTestControls.requireControl;
import static view.GenerateTextTestControls.requireLabel;
import static view.GenerateTextTestControls.textAtStatus;

import app.AppBuilder;
import app.GenerateTextDemo;
import app.Main;
import entities.Corpus;
import entities.CorpusSource;
import entities.SourceType;
import interface_adapter.train_model.TrainModelController;
import java.awt.Frame;
import java.awt.GraphicsEnvironment;
import java.awt.event.WindowEvent;
import java.util.Arrays;
import java.util.List;
import java.util.Optional;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import javax.swing.JButton;
import javax.swing.JFrame;
import javax.swing.JLabel;
import javax.swing.JTextArea;
import javax.swing.JToggleButton;
import javax.swing.SwingUtilities;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * Checks Generate Text wiring in both launchers and window closure during an active training
 * run.
 */
class GenerateTextAppTest {

    @Test
    void generateUseCaseRequiresItsView() throws Exception {
        SwingUtilities.invokeAndWait(() -> assertThrows(IllegalStateException.class,
                () -> new AppBuilder().addGenerateTextUseCase(Optional::empty)));
    }

    @Test
    void exportUseCaseRequiresTheGenerateView() {
        assertThrows(IllegalStateException.class, () -> new AppBuilder().addExportTextUseCase());
    }

    @Test
    void switchingToGenerateLetsTrainingFinish() throws Exception {
        assumeFalse(GraphicsEnvironment.isHeadless(), "Requires a Swing display");
        JFrame frame = onEdt(() -> new AppBuilder().addTrainingView().addGenerateTextView()
                .build());
        CountDownLatch finishTraining = new CountDownLatch(1);
        CompletableFuture<Boolean> interrupted = new CompletableFuture<>();
        try {
            SwingUtilities.invokeAndWait(() -> {
                JLabel heading = requireLabel(frame, "Training run");
                TrainingView training = (TrainingView) SwingUtilities.getAncestorOfClass(
                        TrainingView.class, heading);
                training.setTrainModelController(new TrainModelController(request -> {
                    try {
                        finishTraining.await();
                        interrupted.complete(Thread.currentThread().isInterrupted());
                    } catch (InterruptedException stopped) {
                        interrupted.complete(true);
                    }
                }));
                requireControl(training, JButton.class, "Train").doClick(0);
                requireControl(frame, JToggleButton.class, "Generate").doClick(0);
                assertFalse(training.isVisible());
            });
            finishTraining.countDown();
            assertFalse(interrupted.get(5, TimeUnit.SECONDS));
        } finally {
            finishTraining.countDown();
            SwingUtilities.invokeAndWait(frame::dispose);
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void singleScreenHasNoTrainGenerateSwitch(boolean training) throws Exception {
        assumeFalse(GraphicsEnvironment.isHeadless(), "Requires a Swing display");

        SwingUtilities.invokeAndWait(() -> {
            AppBuilder builder = new AppBuilder();
            if (training) {
                builder.addTrainingView();
            } else {
                builder.addGenerateTextView();
            }

            JFrame frame = builder.build();
            try {
                String heading = training ? "Training run" : "Prompt";
                requireLabel(frame, heading);
                assertNull(findControl(frame, JToggleButton.class, "Train"));
                assertNull(findControl(frame, JToggleButton.class, "Generate"));
                assertEquals(training ? JFrame.DISPOSE_ON_CLOSE : JFrame.DO_NOTHING_ON_CLOSE,
                        frame.getDefaultCloseOperation());
                frame.dispatchEvent(new WindowEvent(frame, WindowEvent.WINDOW_CLOSING));
                assertFalse(frame.isDisplayable());
            } finally {
                frame.dispose();
            }
        });
    }

    @Test
    void closingWhileTrainingInterruptsTheWorker() throws Exception {
        assumeFalse(GraphicsEnvironment.isHeadless(), "Requires a Swing display");
        // The shared corpus starts empty, so give training enough text to keep running until the
        // window closes.
        Corpus corpus = new Corpus(List.of(new CorpusSource("test", SourceType.LOCAL_FILE,
                "abcdefgh ".repeat(500))));
        JFrame frame = onEdt(() -> new AppBuilder().addTrainingView()
                .addTrainModelUseCase(() -> corpus).build());
        CompletableFuture<Void> stopped = new CompletableFuture<>();
        try {
            SwingUtilities.invokeAndWait(() -> {
                requireLabel(frame, "Idle").addPropertyChangeListener("text", event -> {
                    if ("Stopped".equals(event.getNewValue())) {
                        stopped.complete(null);
                    }
                });
                requireControl(frame, JButton.class, "Train").doClick(0);
                assertEquals(JFrame.DISPOSE_ON_CLOSE, frame.getDefaultCloseOperation());
                frame.dispatchEvent(new WindowEvent(frame, WindowEvent.WINDOW_CLOSING));
            });
            stopped.get(5, TimeUnit.SECONDS);
        } finally {
            SwingUtilities.invokeAndWait(frame::dispose);
        }
    }

    @ParameterizedTest(name = "Launch with Hamlet demo model: {0}")
    @ValueSource(booleans = {false, true})
    void launchersSwitchScreensAndRunTheirConfiguredModel(boolean demo) throws Exception {
        assumeFalse(GraphicsEnvironment.isHeadless(), "Requires a Swing display");
        List<Frame> priorWindows = onEdt(() -> Arrays.asList(Frame.getFrames()));

        if (demo) {
            GenerateTextDemo.main(new String[0]);
        } else {
            Main.main(new String[0]);
        }

        // Both launchers schedule window creation on the Swing event thread.
        JFrame frame = onEdt(() -> Arrays.stream(Frame.getFrames())
                .filter(window -> !priorWindows.contains(window) && window.isShowing())
                .filter(window -> window instanceof JFrame
                        && "Text Generation Studio".equals(window.getTitle()))
                .map(JFrame.class::cast)
                .findFirst()
                .orElseThrow(() -> new AssertionError(
                        "Launcher did not open Text Generation Studio")));

        try {
            CompletableFuture<String> result = onEdt(() -> {
                JLabel training = requireLabel(frame, "Training run");
                JLabel prompt = requireLabel(frame, "Prompt");
                assertTrue(training.isShowing());
                assertFalse(prompt.isShowing());

                JToggleButton generateTab = requireControl(frame, JToggleButton.class, "Generate");
                generateTab.doClick(0);
                assertTrue(prompt.isShowing());
                assertFalse(training.isShowing());

                requireControl(frame, JToggleButton.class, "Train").doClick(0);
                assertTrue(training.isShowing());
                assertFalse(prompt.isShowing());
                generateTab.doClick(0);

                GenerateTextView panel = (GenerateTextView) SwingUtilities.getAncestorOfClass(
                        GenerateTextView.class, prompt);
                final CompletableFuture<String> text = textAtStatus(
                        requireLabel(panel, "Idle"), demo ? "Done" : "Failed", outputOf(panel));

                ((JTextArea) prompt.getLabelFor()).setText("Hamlet");
                field(panel, "Maximum new tokens").setText("1");
                requireControl(panel, JButton.class, "Generate").doClick(0);
                return text;
            });

            String output = result.get(5, TimeUnit.SECONDS);
            assertEquals(demo,
                    onEdt(() -> requireControl(frame, JButton.class, "Save Output").isEnabled()));
            if (demo) {
                // Any one complete phrase is a valid result from the random sampler.
                assertTrue(List.of(
                        " To be or not to be,",
                        " that is the question.",
                        " To die, to sleep,",
                        " perchance to dream.",
                        " Ay, there’s the rub.",
                        " What dreams may come."
                ).contains(output), () -> "Unexpected demo output: " + output);
            } else {
                assertEquals("", output);
                SwingUtilities.invokeAndWait(() -> assertTrue(
                        requireLabel(frame, "Train or load a model before generating text.")
                                .isShowing()));
            }
        } finally {
            SwingUtilities.invokeAndWait(frame::dispose);
        }
    }
}
