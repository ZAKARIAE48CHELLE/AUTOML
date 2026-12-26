import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { expect, it } from 'vitest'
import { StatusBadge } from './ui'

const text = (status: string) => renderToStaticMarkup(createElement(StatusBadge, { status })).replace(/<[^>]+>/g, '')

it('every severity of a data alert has its own label', () => {
  expect(['info', 'warning', 'error'].map(text)).toEqual(['Information', 'Avertissement', 'Erreur'])
})
