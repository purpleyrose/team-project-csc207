package view;

import org.junit.jupiter.api.Test;

import javax.swing.JToggleButton;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Tests for {@link SegmentedControl}. */
class SegmentedControlTest {

    /** The first option added starts selected, and later ones don't. */
    @Test
    void theFirstOptionStartsSelected() {
        SegmentedControl control = new SegmentedControl(Theme.BORDER);

        JToggleButton first = control.addOption("One", () -> { });
        JToggleButton second = control.addOption("Two", () -> { });

        assertTrue(first.isSelected());
        assertFalse(second.isSelected());
    }

    /** Clicking an option selects it, deselects the others and runs its action. */
    @Test
    void clickingAnOptionSelectsItAndRunsItsAction() {
        SegmentedControl control = new SegmentedControl(Theme.BORDER);
        List<String> chosen = new ArrayList<>();
        JToggleButton first = control.addOption("One", () -> chosen.add("One"));
        JToggleButton second = control.addOption("Two", () -> chosen.add("Two"));

        second.doClick(0);

        assertTrue(second.isSelected());
        assertFalse(first.isSelected());
        assertEquals(List.of("Two"), chosen);
    }

    /** Selecting an option in code also deselects the others. */
    @Test
    void selectingInCodeKeepsOnlyOneSelected() {
        SegmentedControl control = new SegmentedControl(Theme.BORDER);
        JToggleButton first = control.addOption("One", () -> { });
        JToggleButton second = control.addOption("Two", () -> { });

        second.setSelected(true);

        assertFalse(first.isSelected());
    }

    /** A disabled option can't be chosen. */
    @Test
    void aDisabledOptionCannotBeChosen() {
        SegmentedControl control = new SegmentedControl(Theme.BORDER);
        List<String> chosen = new ArrayList<>();
        JToggleButton first = control.addOption("One", () -> { });
        JToggleButton disabled = control.addOption("Two", () -> chosen.add("Two"));
        disabled.setEnabled(false);

        disabled.doClick(0);

        assertTrue(first.isSelected());
        assertTrue(chosen.isEmpty());
    }

    /** Every option is part of the control, in the order added. */
    @Test
    void optionsAreAddedInOrder() {
        SegmentedControl control = new SegmentedControl(Theme.BORDER);
        control.addOption("One", () -> { });
        control.addOption("Two", () -> { });
        control.addOption("Three", () -> { });

        assertEquals(3, control.getComponentCount());
        assertEquals("Three", ((JToggleButton) control.getComponent(2)).getText());
    }
}
