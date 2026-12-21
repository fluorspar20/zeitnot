/** Names and one-line explanations of the position categories. */
const CATEGORIES: Record<string, [name: string, description: string]> = {
  tactical: ['Tactical', 'only one or two moves keep you better'],
  defensive: ['Defensive', 'you are worse, and only one or two moves hold on'],
  'only-move': ['Only move', 'a level position with a single good move'],
  endgame: ['Endgame', 'few pieces left, no sharp decision'],
  'many-good-moves': ['Many good moves', 'most sensible moves are fine'],
  quiet: ['Quiet', 'no forcing play, a few moves are good'],
}

export const categoryLabel = (c: string): [name: string, description: string] =>
  CATEGORIES[c] ?? [c, '']

export const className = (c: string) => c.charAt(0).toUpperCase() + c.slice(1)
