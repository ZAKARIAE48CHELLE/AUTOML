export function ConfusionMatrixTable({ matrix, labels }: { matrix: number[][]; labels?: string[] | null }) {
  // Runs antérieurs au stockage des libellés : numéro de classe.
  const name = (i: number) => (labels?.length === matrix.length ? labels[i] : `Classe ${i}`)
  return (
    <div className="overflow-auto">
      <table className="w-full border-collapse text-center text-xs">
        <thead>
          <tr>
            <th className="border border-slate-200 bg-slate-50 px-2 py-1 text-left text-slate-500">Réel \ Prédit</th>
            {matrix[0].map((_, j) => (
              <th key={j} className="border border-slate-200 bg-slate-50 px-2 py-1 font-mono text-slate-600">{name(j)}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => (
            <tr key={i}>
              <th className="border border-slate-200 bg-slate-50 px-2 py-1 text-left font-mono text-slate-600">{name(i)}</th>
              {row.map((val, j) => (
                <td key={j} className={`border border-slate-200 px-2 py-1.5 font-mono font-semibold ${i === j ? 'bg-emerald-50 text-emerald-800' : val > 0 ? 'bg-amber-50 text-amber-800' : 'text-slate-400'}`}>
                  {val}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
