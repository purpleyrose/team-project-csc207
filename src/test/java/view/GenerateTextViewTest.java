package view;

import interface_adapter.generate_text.GenerateTextPresenter;
import interface_adapter.generate_text.GenerateTextViewModel;
import interface_adapter.generate_text.GenerateTextController;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.junit.jupiter.api.Test;

import javax.swing.JLabel;
import javax.swing.JTextArea;
import javax.swing.SwingUtilities;
import java.awt.Component;
import java.awt.Container;
import javax.swing.JButton;
import java.util.concurrent.atomic.AtomicBoolean;


import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Tests stopping generation while the worker is active and while the display timer
 * still has tokens from a completed run.
 *
 * <p>Each scenario runs in a single Swing event so a timer tick cannot reveal a
 * queued token between the simulated click and the assertions.</p>
 */
class GenerateTextViewTest {

    @Test
    void stoppedUpdateKeepsOnlyTextAlreadyVisible() throws Exception {
        SwingUtilities.invokeAndWait(() -> {
            GenerateTextViewModel model = new GenerateTextViewModel();
            GenerateTextPresenter presenter = new GenerateTextPresenter(model);
            model.getState().startGeneration();
            presenter.prepareProgressView("First");
            GenerateTextView view = new GenerateTextView(model);

            JLabel heading = findLabel(view, "Generated text");
            assertNotNull(heading);
            JTextArea output = (JTextArea) heading.getLabelFor();
            assertEquals("First", output.getText());

            presenter.prepareProgressView(" second");
            assertEquals("First", output.getText());
            presenter.prepareStoppedView();

            assertEquals("First", output.getText());
            assertNotNull(findLabel(view, "Stopped"));
        });
    }
    @ParameterizedTest(name = "Stop with workerFinished={0}")
    @ValueSource(booleans = {false, true})
    void stopClickKeepsVisibleTextAndAllowsAnotherRun(boolean workerFinished) throws Exception {
        SwingUtilities.invokeAndWait(() -> {
            GenerateTextViewModel model = new GenerateTextViewModel();
            GenerateTextPresenter presenter = new GenerateTextPresenter(model);
            model.getState().startGeneration();
            presenter.prepareProgressView("First");
            GenerateTextView view = new GenerateTextView(model);

            AtomicBoolean stopCalled = new AtomicBoolean();
            view.setGenerateTextController(new GenerateTextController(request -> presenter.prepareSuccessView()) {
                @Override
                public void stop() {
                    stopCalled.set(true);
                }
            });

            JButton stop = findControl(view, JButton.class, "Stop");
            JButton generate = findControl(view, JButton.class, "Generate");
            JTextArea output = (JTextArea) findLabel(view, "Generated text").getLabelFor();
            assertNotNull(stop);
            assertNotNull(generate);

            presenter.prepareProgressView(" queued");
            if (workerFinished) {
                presenter.prepareSuccessView();
            }

            assertTrue(stop.isEnabled());
            stop.doClick(0);
            assertEquals(!workerFinished, stopCalled.get());

            if (!workerFinished) {
                assertNotNull(findLabel(view, "Stopping"));
                assertFalse(generate.isEnabled());
                assertFalse(stop.isEnabled());
                presenter.prepareProgressView(" late");
                presenter.prepareSuccessView();
            }

            assertEquals("First", output.getText());
            assertNotNull(findLabel(view, "Stopped"));
            assertFalse(stop.isEnabled());
            assertTrue(generate.isEnabled());

            JTextArea prompt = (JTextArea) findLabel(view, "Prompt").getLabelFor();
            prompt.setText("New prompt");
            generate.doClick(0);
            assertEquals("", output.getText());
            assertNotNull(findLabel(view, "Running"));
        });
    }

    /**
     * Finds a label anywhere in the panel by its displayed text.
     *
     * @param parent the container to search
     * @param text the label text to match
     * @return the matching label, or null if it is absent
     */
    private static JLabel findLabel(Container parent, String text) {
        return findControl(parent, JLabel.class, text);
    }

    /**
     * Finds a control by its type and accessible name.
     *
     * @param parent the container to search
     * @param type the control class
     * @param name the accessible name
     * @param <T> the control type
     * @return the matching control, or null if it is absent
     */
    private static <T extends Component> T findControl(Container parent, Class<T> type, String name) {
        for (Component child : parent.getComponents()) {
            if (type.isInstance(child) && name.equals(child.getAccessibleContext().getAccessibleName())) {
                return type.cast(child);
            }
            if (child instanceof Container) {
                T match = findControl((Container) child, type, name);
                if (match != null) {
                    return match;
                }
            }
        }
        return null;
    }
}
