/**
 * The note under a server result when the patient's symptom text was combined with the photo.
 * Uses the app's real i18n setup so the English and Urdu strings are checked too.
 */
import { render, screen } from '@testing-library/react';
import { describe, it, expect, afterEach } from 'vitest';
import i18n from '../i18n/i18n';
import SymptomFusionNote from '../components/common/SymptomFusionNote';

const fused = {
  text_used: true,
  top_condition: 'Tinea',
  confidence_score: 0.52,
  image_only_condition: 'Eczema',
  image_only_confidence: 0.414,
};

describe('SymptomFusionNote', () => {
  afterEach(() => i18n.changeLanguage('en'));

  it('SUCCESS: says the symptoms were used and shows the photo-only result', async () => {
    await i18n.changeLanguage('en');
    render(<SymptomFusionNote data={fused} />);
    expect(screen.getByText(/photo and the symptoms you described/i)).toBeInTheDocument();
    expect(screen.getByText('Photo alone: Eczema (41%)')).toBeInTheDocument();
  });

  it('SUCCESS: renders in Urdu', async () => {
    await i18n.changeLanguage('ur');
    render(<SymptomFusionNote data={fused} />);
    expect(screen.getByText('صرف تصویر کی بنیاد پر: Eczema (41%)')).toBeInTheDocument();
  });

  it('SUCCESS: reads a result still on the phone (image_only object)', async () => {
    await i18n.changeLanguage('en');
    render(<SymptomFusionNote data={{ text_used: true, top_condition: 'Tinea',
      image_only: { top_condition: 'Eczema', confidence_score: 0.59 } }} />);
    expect(screen.getByText('Photo alone: Eczema (59%)')).toBeInTheDocument();
  });

  it.each([
    ['no symptom text', { ...fused, text_used: false }],
    ['an older prediction without the fields', { top_condition: 'Eczema', confidence_score: 0.6 }],
    ['an on-device result', { text_used: false, image_only_condition: null }],
  ])('EDGE: renders nothing for %s', (_, data) => {
    const { container } = render(<SymptomFusionNote data={data} />);
    expect(container).toBeEmptyDOMElement();
  });
});
