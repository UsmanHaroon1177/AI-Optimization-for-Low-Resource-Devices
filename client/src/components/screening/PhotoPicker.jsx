import { useRef } from 'react';
import { useTranslation } from 'react-i18next';
import { Camera, ImagePlus, Images } from 'lucide-react';

const ACCEPT = 'image/jpeg,image/png';

// Phones and tablets: a camera button is worth showing. On a desktop, capture is ignored and it would open the same
// file dialog twice over.
function hasTouchCamera() {
  return Boolean(window.matchMedia?.('(pointer: coarse)').matches || navigator.userAgentData?.mobile);
}

/**
 * Choosing the skin photo: take one with the camera, or pick one already on the device (gallery, files, drag and
 * drop). Two inputs, because `capture` makes a phone open the camera straight away with no way to reach the gallery.
 */
export default function PhotoPicker({ onSelect }) {
  const { t } = useTranslation();
  const galleryRef = useRef(null);
  const cameraRef = useRef(null);
  const openGallery = () => galleryRef.current?.click();

  function handleChange(e) {
    const file = e.target.files?.[0];
    e.target.value = ''; // so choosing the same photo again after removing it still fires
    if (file) onSelect(file);
  }

  function handleDrop(e) {
    e.preventDefault();
    const file = e.dataTransfer.files[0];
    if (file) onSelect(file);
  }

  return (
    <div className="space-y-3">
      <div
        onDragOver={(e) => e.preventDefault()}
        onDrop={handleDrop}
        onClick={openGallery}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => e.key === 'Enter' && openGallery()}
        className="border-2 border-dashed border-line-strong rounded-panel p-12 text-center cursor-pointer hover:border-brand-600 hover:bg-wash transition-colors"
      >
        <ImagePlus size={30} className="text-ink-500 mx-auto mb-3" />
        <p className="text-body font-semibold text-ink-800 m-0">{t('screening.dragDrop')}</p>
        <p className="text-meta text-ink-500 mt-2 mb-0">{t('screening.requirements')}</p>
      </div>

      <div className="flex flex-col sm:flex-row gap-3">
        {hasTouchCamera() && (
          <button type="button" onClick={() => cameraRef.current?.click()} className="btn btn-primary flex-1">
            <Camera size={16} /> {t('screening.captureBtn')}
          </button>
        )}
        <button type="button" onClick={openGallery} className="btn btn-secondary flex-1">
          <Images size={16} /> {t('screening.uploadBtn')}
        </button>
      </div>

      <input
        ref={galleryRef}
        type="file"
        accept={ACCEPT}
        className="hidden"
        data-testid="photo-gallery-input"
        onChange={handleChange}
      />
      <input
        ref={cameraRef}
        type="file"
        accept={ACCEPT}
        capture="environment"
        className="hidden"
        data-testid="photo-camera-input"
        onChange={handleChange}
      />
    </div>
  );
}
