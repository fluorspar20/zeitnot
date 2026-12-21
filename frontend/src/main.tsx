import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './style.css'
import { Trainer } from './trainer/Trainer'

const root = document.getElementById('root')
if (!root) throw new Error('missing #root')
createRoot(root).render(
  <StrictMode>
    <Trainer />
  </StrictMode>,
)
