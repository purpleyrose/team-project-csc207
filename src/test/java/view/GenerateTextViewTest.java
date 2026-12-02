package view;

import interface_adapter.generate_text.GenerateTextPresenter;
import interface_adapter.generate_text.GenerateTextViewModel;
import org.junit.jupiter.api.Test;

import javax.swing.JLabel;
import javax.swing.JTextArea;
import javax.swing.SwingUtilities;
import java.awt.Component;
import java.awt.Container;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;

/** Tests how the Generate screen displays a stopped request. */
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

    /**
     * Finds a label anywhere in the panel by its displayed text.
     *
     * @param parent the container to search
     * @param text the label text to match
     * @return the matching label, or null if it is absent
     */
    private static JLabel findLabel(Container parent, String text) {
        for (Component child : parent.getComponents()) {
            if (child instanceof JLabel && text.equals(((JLabel) child).getText())) {
                return (JLabel) child;
            }
            if (child instanceof Container) {
                JLabel match = findLabel((Container) child, text);
                if (match != null) {
                    return match;
                }
            }
        }
        return null;
    }
}
