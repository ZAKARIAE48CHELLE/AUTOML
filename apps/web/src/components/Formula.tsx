import { useMemo } from 'react'
import katex from 'katex'
import 'katex/dist/katex.min.css'
import { clsx } from '@/lib/format'

type Props = { tex: string; block?: boolean; className?: string }

/**
 * Formule LaTeX rendue par KaTeX. Sûr pour du texte saisi par un utilisateur : `trust: false` désactive
 * \href, \url, \includegraphics et le HTML brut, et KaTeX échappe tout le reste. Une erreur de syntaxe
 * s'affiche en rouge dans la formule au lieu de casser la page (`throwOnError: false`).
 */
export function Formula({ tex, block, className }: Props) {
  const html = useMemo(() => katex.renderToString(tex, { displayMode: !!block, throwOnError: false, trust: false, strict: 'ignore', maxSize: 20, maxExpand: 500 }), [tex, block])
  return <span className={clsx(block ? 'block overflow-x-auto py-1' : 'inline-block', className)} dangerouslySetInnerHTML={{ __html: html }} />
}
