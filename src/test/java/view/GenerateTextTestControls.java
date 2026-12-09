package view;

import java.awt.Component;
import java.awt.Container;
import java.util.concurrent.Callable;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.FutureTask;
import javax.swing.JLabel;
import javax.swing.JTextArea;
import javax.swing.JTextField;
import javax.swing.SwingUtilities;

/** Swing lookups shared by the Generate panel and application tests. */
final class GenerateTextTestControls {
    private GenerateTextTestControls() {}

    static JLabel requireLabel(Container parent, String caption) {
        return requireControl(parent, JLabel.class, caption);
    }

    static JTextField field(Container parent, String caption) {
        return (JTextField) requireLabel(parent, caption).getLabelFor();
    }

    static JTextArea outputOf(Container parent) {
        return (JTextArea) requireLabel(parent, "Generated text").getLabelFor();
    }

    /** Fails the test with the type and accessible name of a missing control. */
    static <T extends Component> T requireControl(Container parent, Class<T> type, String name) {
        T control = findControl(parent, type, name);
        if (control == null) {
            throw new AssertionError("Missing " + type.getSimpleName() + ": " + name);
        }
        return control;
    }

    /** Searches the component tree by the accessible name used by Swing. */
    static <T extends Component> T findControl(Container parent, Class<T> type, String name) {
        for (Component child : parent.getComponents()) {
            if (type.isInstance(child)
                    && name.equals(child.getAccessibleContext().getAccessibleName())) {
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

    /** Lets the JUnit thread read or create Swing state on the event thread. */
    static <T> T onEdt(Callable<T> action) throws Exception {
        FutureTask<T> task = new FutureTask<>(action);
        SwingUtilities.invokeAndWait(task);
        return task.get();
    }

    /** Captures the text at the moment the visible status changes. */
    static CompletableFuture<String> textAtStatus(JLabel status, String expected,
            JTextArea output) {
        CompletableFuture<String> result = new CompletableFuture<>();
        status.addPropertyChangeListener("text", event -> {
            if (expected.equals(event.getNewValue())) {
                result.complete(output.getText());
            }
        });
        return result;
    }
}
