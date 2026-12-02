# Napkin Runbook

## Curation Rules
- Re-prioritize on every read.
- Keep recurring, high-value notes only.
- Max 10 items per category.
- Each item includes date + "Do instead".

## UI Clarity & Microcopy (Highest Priority)
1. **[2026-11-30] Repetitive dark mode detection pattern in every client component**
   Do instead: Extract into a reusable `useIsDark` hook in `lib/hooks.ts` and import it.

2. **[2026-11-30] Loading/empty/error states are inconsistent across pages**
   Do instead: Create shared `LoadingState`, `EmptyState`, `ErrorState` components for consistent UX.

3. **[2026-11-30] Mood button labels use numbers + labels that are hard to scan**
   Do instead: Make mood labels more prominent (bigger text) and add brief helper text explaining the scale.

4. **[2026-11-30] Sleep hours dropdown shows "0h" through "12h" - unclear if 0 means "didn't sleep" or "prefer not to say"**
   Do instead: Add a placeholder option like "Not tracked" or "Prefer not to say" at top.

5. **[2026-11-30] Calendar day buttons disabled state not obvious - users may not know why they can't click empty days**
   Do instead: Add tooltip or change cursor/style for empty days, or show "No entry" on hover.

6. **[2026-11-30] Dashboard stats show "Entries (7d)" - unclear what period the avg mood/sleep covers**
   Do instead: Label as "Avg Mood (7 days)" and "Avg Sleep (7 days)" to match period selector.

7. **[2026-11-30] "Get Support" in navbar for logged-in users is a button, but "Get Support" on dashboard is a link - inconsistent**
   Do instead: Make both consistent (link or button) and same visual weight.

8. **[2026-11-30] Check-in form submit button text changes but doesn't explain what happens after save**
   Do instead: Add brief confirmation toast or inline message "Saved — you can edit anytime today"

9. **[2026-11-30] TrendChart Y-axis labels (1,2,3,4,5) don't show mood labels (Very Low, Low, Neutral, Good, Very Good)**
   Do instead: Add mood labels as secondary text on Y-axis or in tooltip.

10. **[2026-11-30] Signup/Login forms lack password requirements hint and "forgot password" link**
    Do instead: Add password hint (min 6 chars) and link to password reset (even if not implemented yet).

## Code Structure & Patterns
1. **[2026-11-30] Multiple components duplicate `useEffect` for dark mode detection**
   Do instead: Create `useTheme` or `useIsDark` hook in `src/lib/hooks.ts`.

2. **[2026-11-30] Color logic (getMoodYellowShade, getMoodTextColor) lives in utils but used with inline styles**
   Do instead: Consider CSS variables for mood colors to avoid inline styles.

## Build & Config
1. **[2026-11-30] Build passes with Turbopack but warns about package-lock.json outside git root**
   Do instead: Run build from repo root or set `turbopack.root` in next.config.ts.