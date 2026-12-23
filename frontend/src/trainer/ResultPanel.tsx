import { formatScore } from '../analysis/useAnalysis'
import type { AttemptResult } from '../api'
import { categoryLabel, className } from '../labels'

const seconds = (s: number) => `${s.toFixed(1)} s`

export function headline(r: AttemptResult): string {
  switch (r.verdict) {
    case 'no-move':
      return 'No move played'
    case 'inaccurate':
      return r.within_budget ? 'In time, but not a good move' : 'Not a good move, and too slow'
    default: {
      const move = r.verdict === 'best' ? 'Best move' : 'Good move'
      return r.within_budget ? `${move}, in time` : `${move}, but too slow`
    }
  }
}

interface Props {
  result: AttemptResult
  side: 'w' | 'b'
  onNext: () => void
  onAnalyse: () => void
}

export function ResultPanel({ result: r, side, onNext, onAnalyse }: Props) {
  const success = r.acceptable && r.within_budget
  return (
    <section className="result" aria-live="polite">
      <h2 className={success ? 'good' : r.acceptable ? 'mixed' : 'bad'}>{headline(r)}</h2>
      {r.move_san && r.loss_win_pct !== null && (
        <p>
          You played <strong>{r.move_san}</strong>
          {r.is_best
            ? ', the engine’s first choice.'
            : r.loss_win_pct < 0.05
              ? ', as good as the engine’s first choice.'
              : `, giving up ${r.loss_win_pct.toFixed(1)} points of winning chance.`}
        </p>
      )}

      <h3>Your time: {seconds(r.time_ms / 1000)}</h3>
      <table>
        <thead>
          <tr>
            <th>Time control</th>
            <th>Budget</th>
            <th>You</th>
            <th>{r.target_rating}s who succeed</th>
          </tr>
        </thead>
        <tbody>
          {Object.entries(r.budgets).map(([name, b]) => (
            <tr key={name} className={name === r.tc_class ? 'current' : ''}>
              <td>{className(name)}</td>
              <td>{seconds(b.budget_s)}</td>
              <td className={b.within ? 'good' : 'bad'}>
                {r.move_uci === null ? 'no move' : b.within ? 'in time' : 'too slow'}
              </td>
              <td>
                {Math.round(b.solve_rate * 100)}%
                {b.sparse && <span title="Based on few games at this rating"> *</span>}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="note">
        Estimated for this position from real games.
        {Object.values(r.budgets).some((b) => b.sparse) && ' * Based on few games at this rating.'}
      </p>

      <h3>Engine’s moves</h3>
      <table>
        <thead>
          <tr>
            <th>Move</th>
            <th>Evaluation for {side === 'w' ? 'White' : 'Black'}</th>
            <th>Winning chance</th>
            <th></th>
          </tr>
        </thead>
        <tbody>
          {r.lines.map((line) => (
            <tr key={line.uci} className={line.uci === r.move_uci ? 'current' : ''}>
              <td>{line.san}</td>
              <td>{formatScore(line.cp, line.mate)}</td>
              <td>{line.win_pct.toFixed(0)}%</td>
              <td className={line.acceptable ? 'good' : 'bad'}>{line.acceptable ? 'good' : ''}</td>
            </tr>
          ))}
        </tbody>
      </table>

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

      <p>{categoryLabel(r.category).join(': ')}</p>
      <p className="note">
        From a {r.source_tc_class} game by a {r.source_rating} player (
        <a href={r.source_url} target="_blank" rel="noreferrer">
          view on Lichess
        </a>
        )
      </p>
      <div className="actions">
        <button type="button" className="primary" autoFocus onClick={onNext}>
          Next position
        </button>
        <button type="button" onClick={onAnalyse}>
          Analyze
        </button>
      </div>
    </section>
  )
}
