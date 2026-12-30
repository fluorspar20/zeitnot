import type { AttemptResult } from '../api'

/** What others play here, and the game the position is from. */
export function AttemptDetails({ result: r }: { result: AttemptResult }) {
  return (
    <>
      {r.human_moves.length > 0 && (
        <>
          <h3>What {r.target_rating}s play here</h3>
          <table>
            <thead>
              <tr>
                <th>Move</th>
                <th>Share</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {r.human_moves.map((m) => (
                <tr key={m.uci} className={m.uci === r.move_uci ? 'current' : ''}>
                  <td>{m.san}</td>
                  <td>{m.share < 0.01 ? '<1' : Math.round(m.share * 100)}%</td>
                  <td className={m.acceptable ? 'good' : 'bad'}>
                    {m.acceptable === null ? '' : m.acceptable ? 'good' : 'not good'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="note">Predicted by Maia-3, a model of human play trained on blitz games.</p>
        </>
      )}

      <p className="note">
        From a {r.source_tc_class} game by a {r.source_rating} player (
        <a href={r.source_url} target="_blank" rel="noreferrer">
          view on Lichess
        </a>
        )
      </p>
    </>
  )
}
