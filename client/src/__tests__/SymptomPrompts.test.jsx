/**
 * The symptom step's example and tap-to-add answers (components/screening/SymptomPrompts.jsx).
 * Real i18n, so both languages' sentences are checked.
 */
import { useState } from 'react';
import { render, screen, fireEvent } from '@testing-library/react';
import { describe, it, expect, afterEach } from 'vitest';
import i18n from '../i18n/i18n';
import SymptomPrompts from '../components/screening/SymptomPrompts';
import { toggleSentence, QUESTIONS } from '../components/screening/symptomQuestions';
import en from '../i18n/en.json';
import ur from '../i18n/ur.json';

function Harness({ initial = '' }) {
  const [text, setText] = useState(initial);
  return (
    <>
      <SymptomPrompts value={text} onChange={setText} />
      <output data-testid="text">{text}</output>
    </>
  );
}

const text = () => screen.getByTestId('text').textContent;

describe('toggleSentence', () => {
  it('SUCCESS: appends to typed text and removes on a second tap', () => {
    const once = toggleSentence('mujhe kharish hai', 'It is on my feet.');
    expect(once).toBe('mujhe kharish hai It is on my feet.');
    expect(toggleSentence(once, 'It is on my feet.')).toBe('mujhe kharish hai');
  });
});

describe('SymptomPrompts', () => {
  afterEach(() => i18n.changeLanguage('en'));

  it('SUCCESS: shows an example and adds the tapped answers as English sentences', async () => {
    await i18n.changeLanguage('en');
    render(<Harness />);
    expect(screen.getByText(/itchy red ring on my inner thigh/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Groin / thighs' }));
    fireEvent.click(screen.getByRole('button', { name: 'Someone at home has it too' }));
    expect(text()).toBe('It is in my groin and inner thighs. Someone at home has the same thing.');
    expect(screen.getByRole('button', { name: 'Groin / thighs' })).toHaveAttribute('aria-pressed', 'true');
  });

  it('SUCCESS: adds Urdu sentences in the Urdu interface', async () => {
    await i18n.changeLanguage('ur');
    render(<Harness />);
    fireEvent.click(screen.getByRole('button', { name: 'سر' }));
    expect(text()).toBe('یہ سر پر ہے۔');
  });

  it('SUCCESS: a single-answer question keeps one answer', async () => {
    await i18n.changeLanguage('en');
    render(<Harness />);
    fireEvent.click(screen.getByRole('button', { name: 'A lot' }));
    fireEvent.click(screen.getByRole('button', { name: 'No' }));
    expect(text()).toBe('It does not itch.');
  });

  it('EDGE: keeps what the patient typed when answers are removed', async () => {
    await i18n.changeLanguage('en');
    render(<Harness initial="red patch on arm" />);
    const feet = screen.getByRole('button', { name: 'Feet' });
    fireEvent.click(feet);
    fireEvent.click(feet);
    expect(text()).toBe('red patch on arm');
  });

  it('SUCCESS: every answer has a label and a sentence in both languages, and no sentence contains another', () => {
    for (const lang of [en, ur]) {
      const sentences = QUESTIONS.flatMap((q) => q.options.map((o) => lang.symptomPrompts.s[o]));
      QUESTIONS.forEach((q) => q.options.forEach((o) => expect(lang.symptomPrompts.o[o]).toBeTruthy()));
      sentences.forEach((a) => sentences.forEach((b) => { if (a !== b) expect(b.includes(a)).toBe(false); }));
    }
  });
});
