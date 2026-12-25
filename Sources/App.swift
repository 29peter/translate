import SwiftUI
import Translation
import WhisperKit

@main
struct GreekCaptionsApp: App {
    var body: some Scene { WindowGroup { ContentView() } }
}

final class SampleBuffer: @unchecked Sendable {
    private let lock = NSLock()
    private var data: [Float] = []
    func add(_ s: [Float]) { lock.lock(); data += s; lock.unlock() }
    // Returns a chunk after a pause (min 1.5 s) or at 5 s. 16 kHz audio.
    func take() -> [Float]? {
        lock.lock(); defer { lock.unlock() }
        guard data.count > 24_000 else { return nil }
        let tail = data.suffix(6_400)
        let quiet = tail.map { abs($0) }.reduce(0, +) / Float(tail.count) < 0.008
        guard quiet || data.count > 80_000 else { return nil }
        let out = data
        data = []
        let loud = out.contains { abs($0) > 0.03 }
        return loud ? out : nil
    }
}

@MainActor
final class Captioner: ObservableObject {
    @Published var lines: [String] = []
    @Published var status = "Loading model (first run needs internet)..."
    private var queue: [String] = []
    private var whisper: WhisperKit?
    private let buffer = SampleBuffer()

    func start() async {
        guard whisper == nil else { return }
        do {
            let pipe = try await WhisperKit(WhisperKitConfig(model: "small_216MB"))
            whisper = pipe
            guard await AudioProcessor.requestRecordPermission() else {
                status = "Allow the microphone in Settings"; return
            }
            let buf = buffer
            try pipe.audioProcessor.startRecordingLive(callback: { buf.add($0) })
            status = "Listening..."
            let options = DecodingOptions(task: .translate, language: "el",
                                          skipSpecialTokens: true, withoutTimestamps: true)
            while !Task.isCancelled {
                if let chunk = buffer.take() {
                    let results = try await pipe.transcribe(audioArray: chunk, decodeOptions: options)
                    let text = results.map(\.text).joined(separator: " ")
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                    if !text.isEmpty { queue.append(text) }
                }
                try await Task.sleep(nanoseconds: 200_000_000)
            }
        } catch { status = "Error: \(error.localizedDescription)" }
    }

    func next() -> String? { queue.isEmpty ? nil : queue.removeFirst() }
    func show(_ s: String) { lines.append(s); if lines.count > 100 { lines.removeFirst() } }
}

struct ContentView: View {
    @StateObject private var model = Captioner()
    @State private var target = "ar"
    @State private var config = TranslationSession.Configuration(
        source: Locale.Language(identifier: "en"), target: Locale.Language(identifier: "ar"))

    var body: some View {
        VStack {
            Text(model.status)
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 8) {
                        ForEach(Array(model.lines.enumerated()), id: \.offset) { i, line in
                            Text(line).frame(maxWidth: .infinity, alignment: .leading).id(i)
                        }
                    }
                }
                .onChange(of: model.lines) { proxy.scrollTo(model.lines.count - 1) }
            }
            HStack {
                button("العربية", "ar")
                button("English", "en")
            }
        }
        .padding()
        .font(.custom("ArialMT", size: 12))
        .foregroundStyle(.green)
        .background(Color.black.ignoresSafeArea())
        .task {
            UIApplication.shared.isIdleTimerDisabled = true
            await model.start()
        }
        .translationTask(config) { session in
            do { try await session.prepareTranslation() }
            catch { await model.show("Translation not ready: \(error.localizedDescription)") }
            while !Task.isCancelled {
                if let english = await model.next() {
                    if target == "en" {
                        await model.show(english)
                    } else {
                        do {
                            let out = try await session.translate(english).targetText
                            await model.show(out)
                        } catch { await model.show(english + "\n(no Arabic translation)") }
                    }
                } else {
                    try? await Task.sleep(nanoseconds: 200_000_000)
                }
            }
        }
    }

    private func button(_ title: String, _ code: String) -> some View {
        Button(title) { target = code }
            .frame(maxWidth: .infinity)
            .padding(10)
            .border(target == code ? Color.green : Color.gray)
    }
}
