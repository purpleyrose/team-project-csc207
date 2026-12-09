package view;

import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeFalse;
import static view.GenerateTextTestControls.findControl;
import static view.GenerateTextTestControls.onEdt;
import static view.GenerateTextTestControls.requireControl;

import app.AppBuilder;
import java.awt.GraphicsEnvironment;
import javax.swing.JButton;
import javax.swing.JFrame;
import javax.swing.JToggleButton;
import javax.swing.SwingUtilities;
import org.junit.jupiter.api.Test;

/** Checks where {@link AppBuilder} puts the Save Model and Load Model buttons. */
class SaveLoadModelAppTest {

    @Test
    void theTopBarHasTheModelButtonsNextToTheNavigation() throws Exception {
        assumeFalse(GraphicsEnvironment.isHeadless(), "Requires a Swing display");
        JFrame frame = onEdt(() -> new AppBuilder()
                .addTrainingView().addTrainModelUseCase()
                .addGenerateTextView().addGenerateTextUseCase()
                .addSaveLoadModelUseCase()
                .build());
        try {
            SwingUtilities.invokeAndWait(() -> {
                requireControl(frame, JToggleButton.class, "Train");
                requireControl(frame, JToggleButton.class, "Generate");
                assertTrue(requireControl(frame, JButton.class, "Save Model").isEnabled());
                assertTrue(requireControl(frame, JButton.class, "Load Model").isEnabled());
            });
        } finally {
            SwingUtilities.invokeAndWait(frame::dispose);
        }
    }

    @Test
    void theButtonsAreOnlyAddedWhenRequested() throws Exception {
        assumeFalse(GraphicsEnvironment.isHeadless(), "Requires a Swing display");
        JFrame frame = onEdt(() -> new AppBuilder().addTrainingView().addGenerateTextView()
                .build());
        try {
            SwingUtilities.invokeAndWait(
                    () -> assertNull(findControl(frame, JButton.class, "Load Model")));
        } finally {
            SwingUtilities.invokeAndWait(frame::dispose);
        }
    }

    @Test
    void theButtonsWorkWithSingleScreen() throws Exception {
        assumeFalse(GraphicsEnvironment.isHeadless(), "Requires a Swing display");
        JFrame frame = onEdt(() -> new AppBuilder().addTrainingView().addSaveLoadModelUseCase()
                .build());
        try {
            SwingUtilities.invokeAndWait(() -> {
                assertNull(findControl(frame, JToggleButton.class, "Generate"));
                requireControl(frame, JButton.class, "Save Model");
            });
        } finally {
            SwingUtilities.invokeAndWait(frame::dispose);
        }
    }
}
